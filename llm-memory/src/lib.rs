use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

// Token block length (typically 16 tokens per block in PagedAttention)
pub const BLOCK_SIZE: usize = 16;

#[derive(Debug)]
pub struct PhysicalBlock {
    pub block_id: usize,
    pub ref_count: Arc<AtomicUsize>,
}

impl PhysicalBlock {
    pub fn new(block_id: usize) -> Self {
        Self {
            block_id,
            ref_count: Arc::new(AtomicUsize::new(1)),
        }
    }

    pub fn increment_ref(&self) {
        self.ref_count.fetch_add(1, Ordering::SeqCst);
    }

    pub fn decrement_ref(&self) -> usize {
        self.ref_count.fetch_sub(1, Ordering::SeqCst) - 1
    }
}

pub struct PhysicalBlockPool {
    pub total_blocks: usize,
    free_blocks: Vec<usize>,
    active_blocks: HashMap<usize, PhysicalBlock>,
}

impl PhysicalBlockPool {
    pub fn new(num_blocks: usize) -> Self {
        let free_blocks = (0..num_blocks).collect();
        Self {
            total_blocks: num_blocks,
            free_blocks,
            active_blocks: HashMap::new(),
        }
    }

    pub fn allocate(&mut self) -> Option<usize> {
        if let Some(id) = self.free_blocks.pop() {
            let block = PhysicalBlock::new(id);
            self.active_blocks.insert(id, block);
            Some(id)
        } else {
            None
        }
    }

    pub fn share_block(&mut self, id: usize) -> bool {
        if let Some(block) = self.active_blocks.get(&id) {
            block.increment_ref();
            true
        } else {
            false
        }
    }

    pub fn release(&mut self, id: usize) {
        let mut reclaim = false;
        if let Some(block) = self.active_blocks.get(&id) {
            if block.decrement_ref() == 0 {
                reclaim = true;
            }
        }
        if reclaim {
            self.active_blocks.remove(&id);
            self.free_blocks.push(id);
        }
    }
}

// 2. Lock-free Concurrent Radix Tree for Prefix Cache Tracking
pub struct RadixNode {
    pub tokens: Vec<u32>,
    pub block_ids: Vec<usize>,
    pub children: HashMap<u32, Arc<RadixNode>>,
}

pub struct RadixTreeCache {
    root: Arc<RadixNode>,
}

impl RadixTreeCache {
    pub fn new() -> Self {
        Self {
            root: Arc::new(RadixNode {
                tokens: Vec::new(),
                block_ids: Vec::new(),
                children: HashMap::new(),
            }),
        }
    }

    /// Tries to find matching prefix token blocks in the cache.
    pub fn match_prefix(&self, tokens: &[u32]) -> (usize, Vec<usize>) {
        let mut matched_len = 0;
        let mut matched_blocks = Vec::new();
        let mut current_node = self.root.clone();

        while matched_len < tokens.len() {
            let next_token = tokens[matched_len];
            if let Some(child) = current_node.children.get(&next_token) {
                // Verify the child node's entire token sequence matches
                let mut child_match = true;
                for (i, &t) in child.tokens.iter().enumerate() {
                    if matched_len + i >= tokens.len() || tokens[matched_len + i] != t {
                        child_match = false;
                        break;
                    }
                }

                if child_match {
                    matched_len += child.tokens.len();
                    matched_blocks.extend_from_slice(&child.block_ids);
                    current_node = child.clone();
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        (matched_len, matched_blocks)
    }
}

// 3. Static Flat Arena Allocator for mobile/edge/IoT (Guarantees zero dynamic allocation during runtime)
pub struct FlatArena {
    buffer: Vec<u8>,
    capacity: usize,
    offset: UnsafeCell<usize>,
}

impl FlatArena {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            buffer: vec![0u8; capacity_bytes],
            capacity: capacity_bytes,
            offset: UnsafeCell::new(0),
        }
    }

    pub unsafe fn allocate(&self, size: usize, align: usize) -> Option<*mut u8> {
        let base_addr = self.buffer.as_ptr() as usize;
        let current_offset = *self.offset.get();
        let current_addr = base_addr + current_offset;
        let aligned_addr = (current_addr + align - 1) & !(align - 1);
        let aligned_offset = aligned_addr - base_addr;

        if aligned_offset + size <= self.capacity {
            *self.offset.get() = aligned_offset + size;
            Some(aligned_addr as *mut u8)
        } else {
            None // Out of memory in this pre-allocated arena
        }
    }

    pub fn reset(&self) {
        unsafe {
            *self.offset.get() = 0;
        }
    }

    pub fn usage_bytes(&self) -> usize {
        unsafe { *self.offset.get() }
    }
}

// 4. Unified Memory shared pointer structure
pub struct UnifiedPointer<T> {
    raw_ptr: *mut T,
}

impl<T> UnifiedPointer<T> {
    pub fn new(val: T) -> Self {
        let boxed = Box::new(val);
        Self {
            raw_ptr: Box::into_raw(boxed),
        }
    }

    pub fn as_ptr(&self) -> *mut T {
        self.raw_ptr
    }

    pub unsafe fn as_ref(&self) -> &T {
        &*self.raw_ptr
    }

    pub unsafe fn as_mut(&self) -> &mut T {
        &mut *self.raw_ptr
    }
}

impl<T> Drop for UnifiedPointer<T> {
    fn drop(&mut self) {
        unsafe {
            let _ = Box::from_raw(self.raw_ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_physical_block_pool() {
        let mut pool = PhysicalBlockPool::new(10);
        assert_eq!(pool.total_blocks, 10);

        let id = pool.allocate().unwrap();
        assert_eq!(id, 9); // LIFO stack order pop
        assert!(pool.share_block(id));

        // Releasing once decrements ref count but does not free
        pool.release(id);

        // Releasing second time frees the block
        pool.release(id);

        let id2 = pool.allocate().unwrap();
        assert_eq!(id2, 9); // Reclaimed!
    }

    #[test]
    fn test_flat_arena() {
        let arena = FlatArena::new(1024);
        assert_eq!(arena.usage_bytes(), 0);

        unsafe {
            let ptr1 = arena.allocate(100, 8).unwrap();
            assert!(ptr1 as usize % 8 == 0);
            assert_eq!(arena.usage_bytes(), 100);

            let ptr2 = arena.allocate(50, 64).unwrap();
            assert!(ptr2 as usize % 64 == 0);

            arena.reset();
            assert_eq!(arena.usage_bytes(), 0);
        }
    }

    #[test]
    fn test_unified_pointer() {
        let uptr = UnifiedPointer::new(42i32);
        unsafe {
            assert_eq!(*uptr.as_ref(), 42i32);
            *uptr.as_mut() = 100;
            assert_eq!(*uptr.as_ref(), 100i32);
        }
    }

    #[test]
    fn test_pool_zero_capacity() {
        let mut pool = PhysicalBlockPool::new(0);
        assert_eq!(pool.total_blocks, 0);
        assert!(pool.allocate().is_none());
        assert!(!pool.share_block(0));
    }

    #[test]
    fn test_pool_allocate_exhaust_and_reuse() {
        let mut pool = PhysicalBlockPool::new(3);
        let a = pool.allocate().unwrap();
        let b = pool.allocate().unwrap();
        let c = pool.allocate().unwrap();
        assert!(pool.allocate().is_none());
        pool.release(b);
        let reused = pool.allocate().unwrap();
        assert_eq!(reused, b);
    }

    #[test]
    fn test_pool_share_nonexistent() {
        let mut pool = PhysicalBlockPool::new(5);
        assert!(!pool.share_block(999));
    }

    #[test]
    fn test_pool_release_nonexistent() {
        let mut pool = PhysicalBlockPool::new(5);
        pool.release(999); // should not panic
    }

    #[test]
    fn test_radix_tree_empty_cache() {
        let cache = RadixTreeCache::new();
        let tokens = vec![1u32, 2, 3];
        let (matched, blocks) = cache.match_prefix(&tokens);
        assert_eq!(matched, 0);
        assert!(blocks.is_empty());
    }

    #[test]
    fn test_radix_tree_empty_tokens() {
        let cache = RadixTreeCache::new();
        let (matched, blocks) = cache.match_prefix(&[]);
        assert_eq!(matched, 0);
        assert!(blocks.is_empty());
    }

    #[test]
    fn test_arena_zero_capacity() {
        let arena = FlatArena::new(0);
        assert_eq!(arena.usage_bytes(), 0);
        unsafe {
            assert!(arena.allocate(1, 1).is_none());
        }
    }

    #[test]
    fn test_arena_allocate_exact_capacity() {
        let arena = FlatArena::new(64);
        unsafe {
            let ptr = arena.allocate(64, 1).unwrap();
            assert!(!ptr.is_null());
            assert_eq!(arena.usage_bytes(), 64);
            assert!(arena.allocate(1, 1).is_none());
        }
    }

    #[test]
    fn test_arena_oversize_allocation() {
        let arena = FlatArena::new(16);
        unsafe {
            assert!(arena.allocate(32, 1).is_none());
        }
    }

    #[test]
    fn test_arena_multiple_resets() {
        let arena = FlatArena::new(128);
        unsafe {
            arena.allocate(40, 8).unwrap();
            arena.reset();
            assert_eq!(arena.usage_bytes(), 0);
            arena.allocate(80, 4).unwrap();
            assert_eq!(arena.usage_bytes(), 80);
            arena.reset();
        }
        assert_eq!(arena.usage_bytes(), 0);
    }

    #[test]
    fn test_unified_pointer_large_type_no_crash() {
        let data = vec![1u8; 10000];
        let uptr = UnifiedPointer::new(data);
        unsafe {
            let retrieved = uptr.as_ref();
            assert_eq!(retrieved.len(), 10000);
            assert_eq!(retrieved[0], 1);
        }
    }
}
