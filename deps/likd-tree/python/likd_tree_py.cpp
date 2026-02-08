/*
Copyright 2026 Liu Yang
Distributed under MIT license. See LICENSE for more information.
*/

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <cmath>
#include "likd_tree.hpp"

namespace py = pybind11;

// Simple Point struct compatible with likd-tree
struct Point {
    float x, y, z;
    int idx;  // Point index for identification
    Point() : x(0), y(0), z(0), idx(-1) {}
    Point(float x_, float y_, float z_) : x(x_), y(y_), z(z_), idx(-1) {}
};

using PointType = Point;

// Global point index counter
int g_next_point_idx = 0;

PYBIND11_MODULE(likd_tree, m) {
    m.doc() = "likd-tree: A Lightweight Incremental KD-Tree for dynamic point insertion";

    // Bind KDTree class
    py::class_<KDTree<PointType>>(m, "KDTree")
        .def(py::init<>())
        
        .def("build", 
             [](KDTree<PointType>& tree, py::object points_obj) {
                 g_next_point_idx = 0;  // Reset counter at start of build
                 auto points_array = py::array_t<float>::ensure(points_obj);
                 auto buf = points_array.request();
                 if (buf.ndim != 2 || buf.shape[1] != 3) {
                     throw std::runtime_error("Input array must be Nx3");
                 }
                 
                 float* ptr = static_cast<float*>(buf.ptr);
                 PointVector<PointType> points;
                 points.reserve(buf.shape[0]);
                 
                 for (size_t i = 0; i < buf.shape[0]; ++i) {
                     PointType p(ptr[i * 3], ptr[i * 3 + 1], ptr[i * 3 + 2]);
                     p.idx = g_next_point_idx++;
                     points.push_back(p);
                 }
                 tree.build(points);
             },
             "points")
        
        .def("add_points", 
             [](KDTree<PointType>& tree, py::object points_obj, bool wait_for_rebuild) {
                 auto points_array = py::array_t<float>::ensure(points_obj);
                 auto buf = points_array.request();
                 if (buf.ndim != 2 || buf.shape[1] != 3) {
                     throw std::runtime_error("Input array must be Nx3");
                 }
                 
                 float* ptr = static_cast<float*>(buf.ptr);
                 PointVector<PointType> points;
                 points.reserve(buf.shape[0]);
                 
                 for (size_t i = 0; i < buf.shape[0]; ++i) {
                     PointType p(ptr[i * 3], ptr[i * 3 + 1], ptr[i * 3 + 2]);
                     p.idx = g_next_point_idx++;
                     points.push_back(p);
                 }
                 tree.addPoints(points, wait_for_rebuild);
             },
             py::arg("points"), py::arg("wait_for_rebuild") = false)
        
        .def("nearest_neighbors",
             [](const KDTree<PointType>& tree, py::object queries_obj) {
                 auto queries_array = py::array_t<float>::ensure(queries_obj);
                 auto buf = queries_array.request();
                 if (buf.ndim != 2 || buf.shape[1] != 3) {
                     throw std::runtime_error("Input array must be Nx3");
                 }
                 
                 float* ptr = static_cast<float*>(buf.ptr);
                 PointVector<PointType> queries;
                 queries.reserve(buf.shape[0]);
                 
                 for (size_t i = 0; i < buf.shape[0]; ++i) {
                     queries.push_back(PointType(
                         ptr[i * 3],
                         ptr[i * 3 + 1],
                         ptr[i * 3 + 2]
                     ));
                 }
                 
                 PointVector<PointType> results;
                 std::vector<float> distances;
                 tree.nearestNeighbors(queries, results, distances);
                 
                 auto dist_array = py::array_t<float>(distances.size());
                 auto idx_array = py::array_t<int>(results.size());
                 
                 auto dist_buf = dist_array.request();
                 auto idx_buf = idx_array.request();
                 float* dist_ptr = static_cast<float*>(dist_buf.ptr);
                 int* idx_ptr = static_cast<int*>(idx_buf.ptr);
                 
                 for (size_t i = 0; i < results.size(); ++i) {
                     dist_ptr[i] = distances[i];
                     idx_ptr[i] = results[i].idx;
                 }
                 return py::make_tuple(dist_array, idx_array);
             },
             "x")
        
        .def("k_nearest_neighbors",
             [](const KDTree<PointType>& tree, py::object queries_obj, int k) {
                 auto queries_array = py::array_t<float>::ensure(queries_obj);
                 auto buf = queries_array.request();
                 if (buf.ndim != 2 || buf.shape[1] != 3) {
                     throw std::runtime_error("Input array must be Nx3");
                 }
                 
                 float* ptr = static_cast<float*>(buf.ptr);
                 PointVector<PointType> queries;
                 queries.reserve(buf.shape[0]);
                 
                 for (size_t i = 0; i < buf.shape[0]; ++i) {
                     queries.push_back(PointType(
                         ptr[i * 3],
                         ptr[i * 3 + 1],
                         ptr[i * 3 + 2]
                     ));
                 }
                 
                 std::vector<std::vector<PointType>> results;
                 std::vector<std::vector<float>> distances;
                 tree.kNearestNeighbors(queries, k, results, distances);
                 
                 // Return as (N, k) arrays - pad with -1/inf if fewer than k neighbors
                 size_t n_queries = queries.size();
                 auto dist_array = py::array_t<float>({n_queries, static_cast<size_t>(k)});
                 auto idx_array = py::array_t<int>({n_queries, static_cast<size_t>(k)});
                 
                 auto dist_buf = dist_array.request();
                 auto idx_buf = idx_array.request();
                 float* dist_ptr = static_cast<float*>(dist_buf.ptr);
                 int* idx_ptr = static_cast<int*>(idx_buf.ptr);
                 
                 for (size_t i = 0; i < n_queries; ++i) {
                     for (int j = 0; j < k; ++j) {
                         if (j < static_cast<int>(results[i].size())) {
                             dist_ptr[i * k + j] = distances[i][j];
                             idx_ptr[i * k + j] = results[i][j].idx;
                         } else {
                             dist_ptr[i * k + j] = INFINITY;
                             idx_ptr[i * k + j] = -1;
                         }
                     }
                 }
                 return py::make_tuple(dist_array, idx_array);
             },
             py::arg("queries"), py::arg("k"))
        
        .def("has_points_within_radius",
             [](const KDTree<PointType>& tree, py::object queries_obj, float radius) {
                 auto queries_array = py::array_t<float>::ensure(queries_obj);
                 auto buf = queries_array.request();
                 if (buf.ndim != 2 || buf.shape[1] != 3) {
                     throw std::runtime_error("Input array must be Nx3");
                 }
                 
                 float* ptr = static_cast<float*>(buf.ptr);
                 PointVector<PointType> queries;
                 queries.reserve(buf.shape[0]);
                 
                 for (size_t i = 0; i < buf.shape[0]; ++i) {
                     queries.push_back(PointType(
                         ptr[i * 3],
                         ptr[i * 3 + 1],
                         ptr[i * 3 + 2]
                     ));
                 }
                 
                 std::vector<bool> results;
                 tree.hasPointsWithinRadius(queries, radius, results);
                 
                 // Convert to numpy bool array
                 auto result_array = py::array_t<bool>(results.size());
                 auto result_buf = result_array.request();
                 bool* result_ptr = static_cast<bool*>(result_buf.ptr);
                 for (size_t i = 0; i < results.size(); ++i) {
                     result_ptr[i] = results[i];
                 }
                 return result_array;
             },
             py::arg("queries"), py::arg("radius"),
             "Check if any point exists within radius of each query point. Returns bool array.")
        
        .def("size", &KDTree<PointType>::size);
}


