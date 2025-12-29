"""Real-time point cloud viewer using Qt + fastplotlib + qasync.

This viewer integrates with tinman's async runtime while providing
hardware-accelerated 3D visualization via WebGPU (wgpu/fastplotlib).

The key insight is that qasync provides an asyncio event loop that
wraps Qt's event loop. This means:
1. tinman's idle detection (via loop._ready) still works
2. Qt widgets can be updated from async coroutines  
3. The visualization runs smoothly alongside async data processing

Requirements:
    pip install tinman[viewer]
    # Or manually: pip install PyQt6 qasync fastplotlib

Usage:
    # Run live with L2 LiDAR
    python examples/qt_pointcloud_viewer.py live --port 6201
    
    # Playback recorded data (realtime)
    python examples/qt_pointcloud_viewer.py playback logs/ --speed 1.0
    
    # Playback at 2x speed
    python examples/qt_pointcloud_viewer.py playback logs/ --speed 2.0
    
    # Or import and use in your own pipeline
    from examples.qt_pointcloud_viewer import create_viewer_app, PointCloudViewer3D
"""

from __future__ import annotations

import asyncio
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np

from tinman import In
from tinman import timer as timer_module
from tinman.timer import Timer

# Handle imports whether run as script or as module
if __name__ == "__main__":
    # Add parent directory to path when run as script
    sys.path.insert(0, str(Path(__file__).parent.parent))

from examples.unitree_l2_lidar import PointCloud


@dataclass
class ViewerConfig:
    """Configuration for the point cloud viewer."""
    max_history: int = 300  # Number of point cloud frames to keep (at 50Hz = 6 seconds)
    point_size: float = 2.0  # Size of points in pixels
    fade_oldest: bool = True  # Fade older points
    fade_time_seconds: float = 6.0  # Time to fade from full color to gray
    view_range: float = 15.0  # View range in meters
    background_color: tuple[float, float, float, float] = (0.05, 0.05, 0.1, 1.0)
    point_color: tuple[float, float, float] = (1.0, 1.0, 1.0)  # White (newest)
    fade_color: tuple[float, float, float] = (0.2, 0.2, 0.2)  # Dark gray (oldest)
    colorize_by_height: bool = False  # Color points by Z value


@dataclass
class TimestampedCloud:
    """Point cloud with receive timestamp for fade calculation."""
    cloud: PointCloud
    receive_time_ns: int  # When we received this cloud


class PointCloudViewer3D:
    """Real-time 3D point cloud viewer using fastplotlib + Qt.
    
    This class provides:
    1. A tinman node (view method) that receives point clouds
    2. Hardware-accelerated 3D rendering via WebGPU/fastplotlib
    3. Integration with Qt event loop via qasync
    
    Example:
        # Create viewer and get nodes for tinman pipeline
        viewer = PointCloudViewer3D()
        figure = viewer.setup()  # Returns fastplotlib figure
        figure.show()
        
        # Use viewer.view as a tinman node
        graph = Graph.of(sensor.run, l2_decoder, viewer.view)
        await graph.run()
    """
    
    def __init__(self, config: ViewerConfig | None = None):
        self.config = config or ViewerConfig()
        self.point_history: deque[TimestampedCloud] = deque(maxlen=self.config.max_history)
        self._figure = None
        self._scatter = None
        self._needs_update = False
        self._frame_count = 0
        self._total_points = 0
        self._timer: Timer | None = None  # For displaying playback time
        self._mode = "live"  # "live" or "playback"
        self._current_time_ns: int = 0  # Track current time for fading
        
    def setup(self):
        """Initialize fastplotlib figure and scatter plot.
        
        Returns:
            The fastplotlib Figure object (call .show() on it)
        """
        import fastplotlib as fpl
        
        # Create figure with dark background and orbit camera controller
        # OrbitController: left-click rotates around a point, right-click pans, scroll zooms
        self._figure = fpl.Figure(
            size=(1200, 900),
            cameras='3d',
            controller_types='orbit',
        )
        
        # Set background color on the subplot's viewport
        # Note: fastplotlib API varies by version, try different approaches
        subplot = self._figure[0, 0]
        try:
            subplot.viewport.clear_color = self.config.background_color
        except AttributeError:
            try:
                subplot.renderer.clear_color = self.config.background_color
            except AttributeError:
                pass  # Skip if API not available
        
        # Create initial scatter with dummy data
        initial_data = np.zeros((1, 3), dtype=np.float32)
        initial_colors = np.ones((1, 4), dtype=np.float32)
        
        self._scatter = self._figure[0, 0].add_scatter(
            data=initial_data,
            colors=initial_colors,
            sizes=self.config.point_size,
        )
        
        # Set up 3D camera with ~45° viewing angle
        subplot = self._figure[0, 0]
        subplot.camera.fov = 50
        # Position camera and use show_pos to look at origin with Z-up
        subplot.camera.local.position = (5, -5, 3)
        subplot.camera.show_pos((0, 0, 0), up=(0, 0, 1))  # Look at origin, Z is up
        
        # Set orbit controller to rotate around origin
        subplot.controller.target = (0, 0, 0)
        
        # Set title
        self._figure[0, 0].title = "Point Cloud Viewer"
        
        return self._figure
    
    def update_visualization(self):
        """Update the scatter plot with current point history.
        
        This is called from a QTimer in the Qt event loop.
        """
        if not self._needs_update or not self.point_history:
            return
        if self._scatter is None or self._figure is None:
            return
        
        # Get current time for fade calculation
        current_time = self._current_time_ns
        fade_time_ns = int(self.config.fade_time_seconds * 1e9)
            
        # Collect all points with time-based fading
        all_points = []
        all_colors = []
        
        for ts_cloud in self.point_history:
            pcl = ts_cloud.cloud
            if len(pcl.points) == 0:
                continue
            
            # Calculate fade factor based on age in time
            age_ns = current_time - ts_cloud.receive_time_ns
            if self.config.fade_oldest and fade_time_ns > 0:
                # Fade from 1.0 (new) to 0.0 (old) over fade_time_seconds
                fade = 1.0 - min(age_ns / fade_time_ns, 1.0)
                # Clamp fade to [0, 1] - negative ages can happen if time goes backwards
                fade = max(0.0, min(1.0, fade))
            else:
                fade = 1.0
            
            # Debug: print fade values occasionally
            if len(all_points) == 0 and self._frame_count % 30 == 0:
                print(f"🎨 First cloud: age={age_ns/1e9:.3f}s, fade={fade:.2f}, current_time={current_time/1e9:.3f}s, cloud_time={ts_cloud.receive_time_ns/1e9:.3f}s")
            
            # Skip fully faded clouds (optimization)
            if fade <= 0.0:
                continue
            
            all_points.append(pcl.points)
            
            # Create RGBA colors with fade
            n_points = len(pcl.points)
            colors = np.zeros((n_points, 4), dtype=np.float32)
            
            # Interpolate between point_color (new) and fade_color (old)
            new_color = np.array(self.config.point_color)
            old_color = np.array(self.config.fade_color)
            blended = new_color * fade + old_color * (1.0 - fade)
            
            if self.config.colorize_by_height:
                # Color by Z value (height) - creates nice depth visualization
                z_vals = pcl.points[:, 2]
                z_min, z_max = z_vals.min(), z_vals.max()
                if z_max > z_min:
                    z_norm = (z_vals - z_min) / (z_max - z_min)
                else:
                    z_norm = np.zeros_like(z_vals)
                
                # Cool color gradient: blue (low) -> cyan -> green -> yellow -> red (high)
                rainbow_r = np.clip(z_norm * 2 - 0.5, 0, 1)
                rainbow_g = np.clip(1 - np.abs(z_norm - 0.5) * 2, 0, 1)
                rainbow_b = np.clip(1 - z_norm * 2, 0, 1)
                
                # Blend rainbow -> gray based on fade factor
                colors[:, 0] = rainbow_r * fade + old_color[0] * (1 - fade)
                colors[:, 1] = rainbow_g * fade + old_color[1] * (1 - fade)
                colors[:, 2] = rainbow_b * fade + old_color[2] * (1 - fade)
            else:
                colors[:, 0] = blended[0]
                colors[:, 1] = blended[1]
                colors[:, 2] = blended[2]
            
            colors[:, 3] = 1.0  # Full opacity, we fade via color
            all_colors.append(colors)
        
        if all_points:
            combined_points = np.vstack(all_points).astype(np.float32)
            combined_colors = np.vstack(all_colors).astype(np.float32)
            
            # Debug: print point stats
            if self._frame_count % 30 == 1:  # Every ~1 second at 30fps
                num_visible = len(all_points)
                print(f"History: {len(self.point_history)} clouds, "
                      f"Visible: {num_visible} clouds, "
                      f"Total points: {len(combined_points)}, "
                      f"fade_time: {self.config.fade_time_seconds}s")
            
            # fastplotlib scatter can't be resized, so we need to remove and recreate
            subplot = self._figure[0, 0]
            
            # Remove old scatter
            if self._scatter is not None:
                try:
                    subplot.remove_graphic(self._scatter)
                except (ValueError, KeyError):
                    pass  # Already removed or not found
            
            # Create new scatter with updated data
            self._scatter = subplot.add_scatter(
                data=combined_points,
                colors=combined_colors,
                sizes=self.config.point_size,
            )
            
            # Build title with stats
            title_parts = [f"Frames: {self._frame_count}", f"Points: {len(combined_points):,}"]
            
            # Add playback time if in playback mode
            if self._mode == "playback" and self._timer is not None:
                time_ns = self._timer.time_ns()
                time_s = time_ns / 1e9
                title_parts.insert(0, f"Time: {time_s:.2f}s")
            
            self._figure[0, 0].title = f"Point Cloud Viewer | {' | '.join(title_parts)}"
            
        self._needs_update = False
    
    async def view(
        self,
        pcl: Annotated[In[PointCloud], "pointclouds"],
    ):
        """Tinman node that receives point clouds.
        
        Connect this to your L2 decoder's point cloud output.
        The visualization updates automatically via Qt timer.
        """
        async for cloud in pcl:
            # Update current time from the timer
            self._current_time_ns = timer_module.time_ns()
            
            # Wrap in TimestampedCloud with current time
            ts_cloud = TimestampedCloud(cloud=cloud, receive_time_ns=self._current_time_ns)
            self.point_history.append(ts_cloud)
            
            self._needs_update = True
            self._frame_count += 1
            self._total_points += len(cloud.points)


def create_viewer_app():
    """Create a Qt application with qasync event loop.
    
    Returns:
        Tuple of (QApplication, QEventLoop) - use with `with loop:`
        
    Example:
        app, loop = create_viewer_app()
        asyncio.set_event_loop(loop)
        
        async def main():
            # ... your async code ...
            
        with loop:
            loop.run_until_complete(main())
    """
    try:
        from PyQt6.QtWidgets import QApplication
        import qasync
    except ImportError as e:
        print("Missing dependencies for Qt viewer. Install with:")
        print("  pip install tinman[viewer]")
        print("  # Or: pip install PyQt6 qasync fastplotlib")
        raise SystemExit(1) from e
    
    # Create Qt application
    app = QApplication(sys.argv)
    
    # Create qasync event loop (wraps Qt event loop as asyncio loop)
    loop = qasync.QEventLoop(app)
    
    return app, loop


def run_viewer_standalone(
    port: int = 6201,
    duration: float | None = None,
    config: ViewerConfig | None = None,
    log_dir: Path | None = None,
):
    """Run the point cloud viewer as a standalone application.
    
    Args:
        port: UDP port for L2 LiDAR data
        duration: How long to run (None = until closed)
        config: Viewer configuration
        log_dir: Directory to save logs (None = no logging)
    """
    from PyQt6.QtCore import QTimer
    import qasync
    
    from examples.udp_sensor import UdpSensor
    from examples.l2_decoder import l2_decoder
    from tinman import Graph
    
    # Create Qt app and qasync loop
    app, loop = create_viewer_app()
    asyncio.set_event_loop(loop)
    
    # Create viewer
    viewer = PointCloudViewer3D(config)
    figure = viewer.setup()
    
    # Set up Qt timer for visualization updates (30 FPS)
    qt_timer = QTimer()
    qt_timer.timeout.connect(viewer.update_visualization)
    qt_timer.start(33)  # ~30 FPS
    
    async def main():
        """Main async entry point."""
        # Show the figure
        figure.show()
        
        # Create sensor
        sensor = UdpSensor(port=port, duration=duration)
        
        # Build and run pipeline
        graph = Graph.of(
            sensor.run,
            l2_decoder,
            viewer.view,
        )
        
        # Enable logging if requested
        if log_dir is not None:
            from tinman.recording import with_recording
            graph = with_recording(log_dir)(graph)
            print(f"📝 Logging to: {log_dir}")
        
        try:
            await graph.run()
        except asyncio.CancelledError:
            pass
        finally:
            qt_timer.stop()
    
    # Run with qasync
    print(f"Starting Point Cloud Viewer...")
    print(f"Listening for L2 LiDAR data on UDP port {port}")
    print("Press Ctrl+C to exit")
    print()
    
    with loop:
        try:
            loop.run_until_complete(main())
        except KeyboardInterrupt:
            print("\nShutting down...")


def run_viewer_playback(
    log_dir: Path,
    speed: float = 1.0,
    config: ViewerConfig | None = None,
    start_offset: float | None = None,
    end_offset: float | None = None,
):
    """Run the point cloud viewer playing back recorded data.
    
    Args:
        log_dir: Directory containing recorded .blog files
        speed: Playback speed (1.0 = realtime, 2.0 = 2x, inf = fast-forward)
        config: Viewer configuration
        start_offset: Start playback at this offset (seconds from start)
        end_offset: End playback at this offset (seconds from start)
    
    Note:
        Fast-forward mode (speed=inf) works but may not visualize smoothly
        since the Qt timer runs at fixed 30 FPS regardless of data rate.
        For reviewing data quickly, consider using 10x or 20x speed instead.
    """
    from PyQt6.QtCore import QTimer
    
    from tinman import Graph
    from tinman.playback import create_playback_graph
    
    # Create Qt app and qasync loop
    app, loop = create_viewer_app()
    asyncio.set_event_loop(loop)
    
    # Create viewer
    viewer = PointCloudViewer3D(config)
    viewer._mode = "playback"
    figure = viewer.setup()
    
    # Set up Qt timer for visualization updates (30 FPS)
    qt_timer = QTimer()
    qt_timer.timeout.connect(viewer.update_visualization)
    qt_timer.start(33)  # ~30 FPS
    
    async def main():
        """Main async entry point."""
        # Show the figure
        figure.show()
        
        # Build graph with just the viewer
        from examples.l2_decoder import l2_decoder

        graph = Graph.of(viewer.view, l2_decoder)
        
        # Configure for playback - this adds playback nodes for missing channels
        graph = await create_playback_graph(
            graph,
            log_dir,
            speed=speed,
            start_offset=start_offset,
            end_offset=end_offset,
        )
        
        # Give viewer access to timer for time display
        viewer._timer = graph.timer
        
        try:
            await graph.run()
        except asyncio.CancelledError:
            pass
        
        # Playback complete - keep viewer open
        print("\n✅ Playback complete. Close window to exit.")
        viewer._figure[0, 0].title = "Point Cloud Viewer | Playback Complete"
        
        # Keep running until window is closed
        # The canvas itself is the Qt widget
        canvas = figure.canvas
        while canvas.isVisible():
            await asyncio.sleep(0.1)
        
        qt_timer.stop()
    
    # Run with qasync
    speed_str = "fast-forward" if speed == float('inf') else f"{speed}x"
    print(f"Starting Point Cloud Viewer (Playback Mode)...")
    print(f"Playing back from: {log_dir}")
    print(f"Speed: {speed_str}")
    if start_offset is not None:
        print(f"Start offset: {start_offset}s")
    if end_offset is not None:
        print(f"End offset: {end_offset}s")
    print("Press Ctrl+C to exit")
    print()
    
    with loop:
        try:
            loop.run_until_complete(main())
        except KeyboardInterrupt:
            print("\nShutting down...")


def main():
    """Entry point for standalone viewer."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Real-time Point Cloud Viewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Live capture from L2 LiDAR
  python examples/qt_pointcloud_viewer.py live --port 6201
  
  # Live capture with logging
  python examples/qt_pointcloud_viewer.py live --log ./my_capture
  
  # Playback recorded data at realtime speed
  python examples/qt_pointcloud_viewer.py playback logs/ --speed 1.0
  
  # Playback at 2x speed
  python examples/qt_pointcloud_viewer.py playback logs/ --speed 2.0
  
  # Fast-forward playback (as fast as possible)
  python examples/qt_pointcloud_viewer.py playback logs/ --speed inf
  
  # Playback specific time range (10s to 30s)
  python examples/qt_pointcloud_viewer.py playback logs/ --start 10 --end 30
""",
    )
    
    # Common arguments
    parser.add_argument("--max-history", type=int, default=150, help="Max point cloud frames to display (at 50Hz, 150=3s)")
    parser.add_argument("--fade-time", type=float, default=3.0, help="Fade time in seconds")
    parser.add_argument("--no-fade", action="store_true", help="Disable fading of old points")
    parser.add_argument("--no-color", action="store_true", help="Use white instead of height-based colors")
    
    subparsers = parser.add_subparsers(dest="command", help="Mode of operation")
    
    # Live capture subcommand
    live_parser = subparsers.add_parser("live", help="Live capture from L2 LiDAR")
    live_parser.add_argument("--port", type=int, default=6201, help="UDP port (default: 6201)")
    live_parser.add_argument("--duration", type=float, default=None, help="Duration in seconds")
    live_parser.add_argument("--log", type=Path, default=None, help="Directory to save logs")
    
    # Playback subcommand
    playback_parser = subparsers.add_parser("playback", help="Playback recorded data")
    playback_parser.add_argument("log_dir", type=Path, help="Directory containing .blog files")
    playback_parser.add_argument("--speed", type=str, default="1.0", 
                                  help="Playback speed (1.0=realtime, 2.0=2x, 'inf'=fast-forward)")
    playback_parser.add_argument("--start", type=float, default=None, 
                                  help="Start offset in seconds")
    playback_parser.add_argument("--end", type=float, default=None,
                                  help="End offset in seconds")
    
    args = parser.parse_args()
    
    config = ViewerConfig(
        max_history=args.max_history,
        fade_oldest=not args.no_fade,
        fade_time_seconds=args.fade_time,
        colorize_by_height=not args.no_color,
    )
    
    if args.command == "playback":
        # Handle 'inf' string for speed
        speed = args.speed
        if isinstance(speed, str) and speed.lower() == 'inf':
            speed = float('inf')
        else:
            speed = float(speed)
        
        run_viewer_playback(
            log_dir=args.log_dir,
            speed=speed,
            config=config,
            start_offset=args.start,
            end_offset=args.end,
        )
    elif args.command == "live":
        run_viewer_standalone(
            port=args.port,
            duration=args.duration,
            config=config,
            log_dir=args.log,
        )
    else:
        # Default to live mode if no subcommand given
        parser.print_help()
        print("\nNo command specified. Use 'live' for real-time capture or 'playback' for recorded data.")


if __name__ == "__main__":
    main()
