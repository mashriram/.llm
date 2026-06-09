use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::collections::HashMap;
use std::cell::UnsafeCell;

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
        let current_offset = *self.offset.get();
        let aligned_offset = (current_offset + align - 1) & !(align - 1);

        if aligned_offset + size <= self.capacity {
            *self.offset.get() = aligned_offset + size;
            let ptr = self.buffer.as_ptr() as *mut u8;
            Some(ptr.add(aligned_offset))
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
