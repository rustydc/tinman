/*
Copyright 2026 Liu Yang
Distributed under MIT license. See LICENSE for more information.
*/

// likd-tree: A Lightweight Incremental KD-Tree for dynamic point insertion
// with automatic background rebalancing. Header-only C++17 library.

#pragma once

#include <Eigen/Core>
#include <atomic>
#include <execution>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <vector>

constexpr double KDTREE_ALPHA = 0.75;
constexpr int INSERTION_BATCH_SIZE = 100;
constexpr int MIN_SUB_NUM = 8;
#ifdef LIKD_TREE_USE_TBB
#define TREE_PAR std::execution::par
#else
#define TREE_PAR std::execution::seq
#endif

// Default PointTraits for point types with x, y, z members
template <typename PointType>
struct PointTraits {
  static constexpr int DIM = 3;
  static inline float coord(const PointType& pt, int axis) {
    return axis == 0 ? pt.x : (axis == 1 ? pt.y : pt.z);
  }
  static inline float sqrDist(const PointType& a, const PointType& b) {
    float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
  }
};

template <typename PointType>
using PointVector = std::vector<PointType, Eigen::aligned_allocator<PointType>>;

template <typename PointType, typename Traits = PointTraits<PointType>>
class KDTree {
 public:
  struct AABB {
    std::array<float, Traits::DIM> min, max;
    AABB();
    void expand(const PointType& pt);
    void expand(const AABB& box);
    float sqrDist(const PointType& pt) const;
  };

  struct Node {
    Node* left = nullptr;
    Node* right = nullptr;
    Node* parent = nullptr;
    AABB aabb;
    PointType point;
    int axis;
    int subtree_size = 1;
    bool is_left_child = false;  // true if this is parent's left child
    bool need_rebuild = false;
    Node(const PointType& pt, int ax);
    ~Node();
  };

  KDTree();
  ~KDTree();

  void build(const PointVector<PointType>& pts);
  void addPoints(const PointVector<PointType>& pts, bool wait_for_rebuild = false);
  std::pair<const PointType*, float> nearestNeighbors(
      const PointType& query) const;
  void nearestNeighbors(const PointVector<PointType>& queries,
                        PointVector<PointType>& results,
                        std::vector<float>& distances) const;
  
  // K-nearest neighbors for batch queries
  void kNearestNeighbors(const PointVector<PointType>& queries, int k,
                         std::vector<std::vector<PointType>>& results,
                         std::vector<std::vector<float>>& distances) const;
  
  // Fast radius check: does any point exist within radius of query?
  // Returns early as soon as a point is found - much faster than k-NN for occupancy checks.
  bool hasPointWithinRadius(const PointType& query, float radius) const;
  
  // Batch radius check: for each query, is there any point within radius?
  // Returns vector of bools corresponding to each query point.
  void hasPointsWithinRadius(const PointVector<PointType>& queries, float radius,
                             std::vector<bool>& results) const;

  int size() const;

 private:
  Node* insertInternal(Node* node, const PointType& pt, int depth,
                       std::optional<Node**> renode);
  void update(Node* node);
  bool needRebuild(Node* node) const;
  void collect(Node* node, PointVector<PointType>& pts);
  Node* buildRecursive(PointVector<PointType>& pts, size_t l, size_t r,
                       int axis);
  void nearestNeighborInternal(Node* node, const PointType& query,
                               const PointType*& best_pt,
                               float& best_dist2) const;
  void kNearestNeighborInternal(Node* node, const PointType& query, int k,
                                std::vector<std::pair<float, const PointType*>>& heap) const;
  bool hasPointWithinRadiusInternal(Node* node, const PointType& query, float radius2) const;
  bool checkAncestorNeedsRebuild(Node* node) const;
  void backgroundRebuild(std::vector<Node*> nodes_to_rebuild);
  void insertPendingPoints();

  Node* root_ = nullptr;
  mutable std::shared_mutex tree_mutex_;
  std::atomic<bool> rebuilding_{false};
  PointVector<PointType> pending_points_;
  std::mutex pending_mutex_;
};

// AABB: axis-aligned bounding boxes
template <typename PointType, typename Traits>
KDTree<PointType, Traits>::AABB::AABB() {
  for (int i = 0; i < Traits::DIM; ++i) {
    min[i] = std::numeric_limits<float>::max();
    max[i] = std::numeric_limits<float>::lowest();
  }
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::AABB::expand(const PointType& pt) {
  for (int i = 0; i < Traits::DIM; ++i) {
    min[i] = std::min(min[i], Traits::coord(pt, i));
    max[i] = std::max(max[i], Traits::coord(pt, i));
  }
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::AABB::expand(const AABB& box) {
  for (int i = 0; i < Traits::DIM; ++i) {
    min[i] = std::min(min[i], box.min[i]);
    max[i] = std::max(max[i], box.max[i]);
  }
}

template <typename PointType, typename Traits>
float KDTree<PointType, Traits>::AABB::sqrDist(const PointType& pt) const {
  float d2 = 0;
  for (int i = 0; i < Traits::DIM; ++i) {
    float v = Traits::coord(pt, i);
    if (v < min[i])
      d2 += (min[i] - v) * (min[i] - v);
    else if (v > max[i])
      d2 += (v - max[i]) * (v - max[i]);
  }
  return d2;
}

template <typename PointType, typename Traits>
KDTree<PointType, Traits>::Node::Node(const PointType& pt, int ax)
    : point(pt), axis(ax) {
  aabb.expand(pt);
}

template <typename PointType, typename Traits>
KDTree<PointType, Traits>::Node::~Node() {
  delete left;
  delete right;
}

template <typename PointType, typename Traits>
KDTree<PointType, Traits>::KDTree() : root_(nullptr) {}

template <typename PointType, typename Traits>
KDTree<PointType, Traits>::~KDTree() {
  while (rebuilding_.load())
    std::this_thread::yield();
  std::unique_lock<std::shared_mutex> lock(tree_mutex_);
  delete root_;
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::build(const PointVector<PointType>& pts) {
  delete root_;
  if (pts.empty()) {
    root_ = nullptr;
    return;
  }
  PointVector<PointType> tmp = pts;
  root_ = buildRecursive(tmp, 0, tmp.size(), 0);
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::addPoints(const PointVector<PointType>& pts,
                                          bool wait_for_rebuild) {
  // If wait_for_rebuild requested and currently rebuilding, wait first
  if (wait_for_rebuild) {
    while (rebuilding_.load()) {
      std::this_thread::yield();
    }
  }

  // If rebuilding (and not waiting), add points to pending buffer and return
  if (rebuilding_.load()) {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_points_.insert(pending_points_.end(), pts.begin(), pts.end());
    return;
  }

  std::vector<Node*> nodes_to_rebuild;

  // Insertion + filtering phase - protected by exclusive lock
  {
    std::unique_lock<std::shared_mutex> lock(tree_mutex_);
    std::vector<Node*> rebuild_candidates;
    for (const auto& p : pts) {
      Node* renode = nullptr;
      root_ = insertInternal(root_, p, 0, &renode);
      if (renode) {
        rebuild_candidates.push_back(renode);
      }
    }

    // Filter: remove nodes whose ancestors also need rebuild
    for (Node* candidate : rebuild_candidates) {
      if (!checkAncestorNeedsRebuild(candidate)) {
        nodes_to_rebuild.push_back(candidate);
      }
    }
  }

  // Launch background rebuild if needed and not already rebuilding
  if (!nodes_to_rebuild.empty() && !rebuilding_.exchange(true)) {
    std::thread rebuild_thread(&KDTree::backgroundRebuild, this,
                               std::move(nodes_to_rebuild));
    rebuild_thread.detach();
  }
  // Optionally wait for rebuild to complete before returning
  if (wait_for_rebuild) {
    while (rebuilding_.load()) {
      std::this_thread::yield();
    }
  }
}

template <typename PointType, typename Traits>
std::pair<const PointType*, float> KDTree<PointType, Traits>::nearestNeighbors(
    const PointType& query) const {
  std::shared_lock<std::shared_mutex> lock(tree_mutex_);

  if (root_ == nullptr) {
    return {nullptr, INFINITY};
  }

  const PointType* best_pt = nullptr;
  float best_dist2 = INFINITY;
  nearestNeighborInternal(root_, query, best_pt, best_dist2);
  return {best_pt, std::sqrt(best_dist2)};
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::nearestNeighbors(
    const PointVector<PointType>& queries, PointVector<PointType>& results,
    std::vector<float>& distances) const {
  std::shared_lock<std::shared_mutex> lock(tree_mutex_);

  results.resize(queries.size());
  distances.assign(queries.size(), INFINITY);

  // If tree is empty, all queries return INFINITY distance
  if (root_ == nullptr) {
    return;
  }

  std::vector<size_t> indices(queries.size());
  std::iota(indices.begin(), indices.end(), 0);

  std::for_each(TREE_PAR, indices.begin(), indices.end(), [&](size_t i) {
    const PointType* best_pt = nullptr;
    float best_dist2 = INFINITY;
    nearestNeighborInternal(root_, queries[i], best_pt, best_dist2);
    distances[i] = std::sqrt(best_dist2);
    results[i] = *best_pt;
  });
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::kNearestNeighbors(
    const PointVector<PointType>& queries, int k,
    std::vector<std::vector<PointType>>& results,
    std::vector<std::vector<float>>& distances) const {
  std::shared_lock<std::shared_mutex> lock(tree_mutex_);

  results.resize(queries.size());
  distances.resize(queries.size());

  if (root_ == nullptr || k <= 0) {
    return;
  }

  std::vector<size_t> indices(queries.size());
  std::iota(indices.begin(), indices.end(), 0);

  std::for_each(TREE_PAR, indices.begin(), indices.end(), [&](size_t i) {
    // Max-heap: (distance², point*) - largest distance at top
    std::vector<std::pair<float, const PointType*>> heap;
    heap.reserve(k);
    kNearestNeighborInternal(root_, queries[i], k, heap);
    
    // Convert heap to sorted results (closest first)
    std::sort(heap.begin(), heap.end());
    
    results[i].resize(heap.size());
    distances[i].resize(heap.size());
    for (size_t j = 0; j < heap.size(); ++j) {
      distances[i][j] = std::sqrt(heap[j].first);
      results[i][j] = *heap[j].second;
    }
  });
}

template <typename PointType, typename Traits>
int KDTree<PointType, Traits>::size() const {
  return root_ ? root_->subtree_size : 0;
}

template <typename PointType, typename Traits>
typename KDTree<PointType, Traits>::Node*
KDTree<PointType, Traits>::insertInternal(Node* node, const PointType& pt,
                                          int depth,
                                          std::optional<Node**> renode) {
  if (!node)
    return new Node(pt, depth % Traits::DIM);
  int ax = node->axis;
  float v = Traits::coord(pt, ax);
  float nv = Traits::coord(node->point, ax);
  if (v < nv) {
    node->left = insertInternal(node->left, pt, depth + 1, renode);
    node->left->parent = node;
    node->left->is_left_child = true;
  } else {
    node->right = insertInternal(node->right, pt, depth + 1, renode);
    node->right->parent = node;
    node->right->is_left_child = false;
  }
  update(node);
  // Only set need_rebuild to true, never clear it
  // Only delete a node marked by need_rebuild in rebuilding thread
  if (renode && !node->need_rebuild && needRebuild(node)) {
    node->need_rebuild = true;
    **renode = node;
  }
  return node;
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::update(Node* node) {
  node->subtree_size = 1;
  node->aabb = AABB();
  node->aabb.expand(node->point);
  if (node->left) {
    node->subtree_size += node->left->subtree_size;
    node->aabb.expand(node->left->aabb);
  }
  if (node->right) {
    node->subtree_size += node->right->subtree_size;
    node->aabb.expand(node->right->aabb);
  }
}

template <typename PointType, typename Traits>
bool KDTree<PointType, Traits>::needRebuild(Node* node) const {
  int lsz = node->left ? node->left->subtree_size : 0;
  int rsz = node->right ? node->right->subtree_size : 0;
  int maxsz = std::max(lsz, rsz);
  return maxsz > KDTREE_ALPHA * node->subtree_size &&
         node->subtree_size >= MIN_SUB_NUM;
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::collect(Node* node,
                                        PointVector<PointType>& pts) {
  if (!node)
    return;
  pts.push_back(node->point);
  collect(node->left, pts);
  collect(node->right, pts);
}

template <typename PointType, typename Traits>
typename KDTree<PointType, Traits>::Node*
KDTree<PointType, Traits>::buildRecursive(PointVector<PointType>& pts, size_t l,
                                          size_t r, int axis) {
  if (l >= r)
    return nullptr;
  size_t m = l + (r - l) / 2;
  std::nth_element(pts.begin() + l, pts.begin() + m, pts.begin() + r,
                   [&](const PointType& a, const PointType& b) {
                     return Traits::coord(a, axis) < Traits::coord(b, axis);
                   });
  Node* node = new Node(pts[m], axis);
  node->left = buildRecursive(pts, l, m, (axis + 1) % Traits::DIM);
  if (node->left) {
    node->left->parent = node;
    node->left->is_left_child = true;
  }
  node->right = buildRecursive(pts, m + 1, r, (axis + 1) % Traits::DIM);
  if (node->right) {
    node->right->parent = node;
    node->right->is_left_child = false;
  }
  update(node);
  return node;
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::nearestNeighborInternal(
    Node* node, const PointType& query, const PointType*& best_pt,
    float& best_dist2) const {
  if (!node)
    return;
  float d2 = Traits::sqrDist(node->point, query);
  if (d2 < best_dist2) {
    best_dist2 = d2;
    best_pt = &node->point;
  }
  int ax = node->axis;
  float qv = Traits::coord(query, ax);
  float nv = Traits::coord(node->point, ax);
  Node* near = qv < nv ? node->left : node->right;
  Node* far = qv < nv ? node->right : node->left;
  if (near)
    nearestNeighborInternal(near, query, best_pt, best_dist2);
  if (far && far->aabb.sqrDist(query) < best_dist2)
    nearestNeighborInternal(far, query, best_pt, best_dist2);
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::kNearestNeighborInternal(
    Node* node, const PointType& query, int k,
    std::vector<std::pair<float, const PointType*>>& heap) const {
  if (!node)
    return;
  
  float d2 = Traits::sqrDist(node->point, query);
  
  // If heap not full, always add; otherwise only if closer than worst
  if (heap.size() < static_cast<size_t>(k)) {
    heap.push_back({d2, &node->point});
    std::push_heap(heap.begin(), heap.end());  // max-heap by distance
  } else if (d2 < heap.front().first) {
    std::pop_heap(heap.begin(), heap.end());
    heap.back() = {d2, &node->point};
    std::push_heap(heap.begin(), heap.end());
  }
  
  // Get current worst distance (top of max-heap)
  float worst_dist2 = heap.size() < static_cast<size_t>(k) ? INFINITY : heap.front().first;
  
  int ax = node->axis;
  float qv = Traits::coord(query, ax);
  float nv = Traits::coord(node->point, ax);
  Node* near = qv < nv ? node->left : node->right;
  Node* far = qv < nv ? node->right : node->left;
  
  if (near)
    kNearestNeighborInternal(near, query, k, heap);
  
  // Update worst distance after near search
  worst_dist2 = heap.size() < static_cast<size_t>(k) ? INFINITY : heap.front().first;
  
  if (far && far->aabb.sqrDist(query) < worst_dist2)
    kNearestNeighborInternal(far, query, k, heap);
}

template <typename PointType, typename Traits>
bool KDTree<PointType, Traits>::hasPointWithinRadius(const PointType& query, float radius) const {
  std::shared_lock<std::shared_mutex> lock(tree_mutex_);
  if (root_ == nullptr) return false;
  return hasPointWithinRadiusInternal(root_, query, radius * radius);
}

template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::hasPointsWithinRadius(
    const PointVector<PointType>& queries, float radius,
    std::vector<bool>& results) const {
  std::shared_lock<std::shared_mutex> lock(tree_mutex_);
  
  results.resize(queries.size());
  if (root_ == nullptr) {
    std::fill(results.begin(), results.end(), false);
    return;
  }
  
  float radius2 = radius * radius;
  std::vector<size_t> indices(queries.size());
  std::iota(indices.begin(), indices.end(), 0);
  
  std::for_each(TREE_PAR, indices.begin(), indices.end(), [&](size_t i) {
    results[i] = hasPointWithinRadiusInternal(root_, queries[i], radius2);
  });
}

template <typename PointType, typename Traits>
bool KDTree<PointType, Traits>::hasPointWithinRadiusInternal(
    Node* node, const PointType& query, float radius2) const {
  if (!node) return false;
  
  // Check if this node's point is within radius
  float d2 = Traits::sqrDist(node->point, query);
  if (d2 <= radius2) return true;  // Found one! Early exit.
  
  // Use splitting plane to decide search order
  int ax = node->axis;
  float qv = Traits::coord(query, ax);
  float nv = Traits::coord(node->point, ax);
  Node* near = qv < nv ? node->left : node->right;
  Node* far = qv < nv ? node->right : node->left;
  
  // Search near side first (more likely to find hit)
  if (near && hasPointWithinRadiusInternal(near, query, radius2))
    return true;
  
  // Only search far side if its AABB intersects the search sphere
  if (far && far->aabb.sqrDist(query) <= radius2) {
    if (hasPointWithinRadiusInternal(far, query, radius2))
      return true;
  }
  
  return false;
}

template <typename PointType, typename Traits>
bool KDTree<PointType, Traits>::checkAncestorNeedsRebuild(Node* node) const {
  Node* ancestor = node->parent;
  bool needs_rebuild = false;
  while (ancestor) {
    if (ancestor->need_rebuild) {
      needs_rebuild = true;
      break;
    }
    ancestor = ancestor->parent;
  }
  return needs_rebuild;
}

// Background rebuild runs in separate thread
template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::backgroundRebuild(
    std::vector<Node*> nodes_to_rebuild) {
  // Pre-allocate new_nodes for thread-safe parallel access
  std::vector<Node*> new_nodes(nodes_to_rebuild.size());

  // Create index vector for parallel iteration
  std::vector<size_t> indices(nodes_to_rebuild.size());
  std::iota(indices.begin(), indices.end(), 0);

  std::for_each(TREE_PAR, indices.begin(), indices.end(), [&](size_t i) {
    PointVector<PointType> pts;
    collect(nodes_to_rebuild[i], pts);

    new_nodes[i] =
        buildRecursive(pts, 0, pts.size(), nodes_to_rebuild[i]->axis);

    new_nodes[i]->parent = nodes_to_rebuild[i]->parent;
    new_nodes[i]->is_left_child = nodes_to_rebuild[i]->is_left_child;
  });

  // Critical section - swap pointers (brief exclusive lock)
  {
    std::unique_lock<std::shared_mutex> lock(tree_mutex_);

    for (size_t i = 0; i < nodes_to_rebuild.size(); ++i) {
      Node* new_node = new_nodes[i];

      // Update parent's pointer to new subtree
      if (new_node->parent) {
        if (new_node->is_left_child) {
          new_node->parent->left = new_node;
        } else {
          new_node->parent->right = new_node;
        }
      } else {
        // This was the root
        root_ = new_node;
      }
      // Delete old subtree
      delete nodes_to_rebuild[i];
    }
  }
  // try to insert pending points accumulated during rebuild
  // the work will not block qeueries for too long.
  insertPendingPoints();
  // Lock released
  rebuilding_ = false;
}

// Insert pending points that accumulated during rebuild
template <typename PointType, typename Traits>
void KDTree<PointType, Traits>::insertPendingPoints() {
  PointVector<PointType> points_to_insert;

  // Move pending points to local buffer
  {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    if (pending_points_.empty()) {
      return;
    }
    points_to_insert = std::move(pending_points_);
    pending_points_.clear();
  }

  // Insert in small batches to allow queries to interleave
  for (size_t i = 0; i < points_to_insert.size(); i += INSERTION_BATCH_SIZE) {
    {
      std::unique_lock<std::shared_mutex> lock(tree_mutex_);

      size_t end = std::min(i + INSERTION_BATCH_SIZE, points_to_insert.size());
      for (size_t j = i; j < end; ++j) {
        root_ = insertInternal(root_, points_to_insert[j], 0, std::nullopt);
      }
    }
    std::this_thread::yield();
  }
}
