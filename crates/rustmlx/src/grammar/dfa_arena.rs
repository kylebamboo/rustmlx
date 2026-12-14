//! Zero-allocation persistent hash-consed call-stack arena (`StackArena`) and O(1)-reset
//! generation-stamped `u64` visited set (`StampU64Set`) for [`super::dfa::PdaDfaCache`].

use super::pda::MAX_STACK_DEPTH;

const EMPTY_KEY: u64 = u64::MAX;

#[inline]
const fn mix_u64(mut x: u64) -> usize {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    (x ^ (x >> 31)) as usize
}

#[derive(Copy, Clone)]
struct StackNode {
    parent: u32,
    ret_pc: u32,
    depth: u16,
}

/// Persistent hash-consed call-stack arena (`stack_id == 0` is the empty stack).
pub(super) struct StackArena {
    nodes: Vec<StackNode>,
    table: Vec<(u64, u32)>,
}

impl StackArena {
    pub(super) fn new() -> Self {
        Self {
            nodes: vec![StackNode {
                parent: 0,
                ret_pc: 0,
                depth: 0,
            }],
            table: vec![(EMPTY_KEY, 0); 1024],
        }
    }

    #[inline]
    pub(super) fn pop(&self, stack_id: u32) -> Option<(u32, u32)> {
        if stack_id == 0 {
            None
        } else {
            let n = self.nodes[stack_id as usize];
            Some((n.parent, n.ret_pc))
        }
    }

    pub(super) fn push(&mut self, parent: u32, ret_pc: u32) -> Option<u32> {
        let next_depth = self.nodes[parent as usize].depth + 1;
        if (next_depth as usize) > MAX_STACK_DEPTH {
            return None;
        }
        let key = ((parent as u64) << 32) | (ret_pc as u64);
        let mask = self.table.len() - 1;
        let mut slot = mix_u64(key) & mask;
        loop {
            let (k, id) = self.table[slot];
            if k == key {
                return Some(id);
            }
            if k == EMPTY_KEY {
                break;
            }
            slot = (slot + 1) & mask;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(StackNode {
            parent,
            ret_pc,
            depth: next_depth,
        });
        self.table[slot] = (key, id);
        if self.nodes.len() * 2 >= self.table.len() {
            self.rehash();
        }
        Some(id)
    }

    fn rehash(&mut self) {
        let new_cap = self.table.len() * 2;
        let mask = new_cap - 1;
        let mut next = vec![(EMPTY_KEY, 0u32); new_cap];
        for &(k, id) in &self.table {
            if k != EMPTY_KEY {
                let mut s = mix_u64(k) & mask;
                while next[s].0 != EMPTY_KEY {
                    s = (s + 1) & mask;
                }
                next[s] = (k, id);
            }
        }
        self.table = next;
    }
}

/// Generation-stamped open-addressed `u64` set with `O(1)` reset (`cur_gen += 1`).
pub(super) struct StampU64Set {
    keys: Vec<u64>,
    stamps: Vec<u32>,
    cur_gen: u32,
    len: usize,
}

impl StampU64Set {
    pub(super) fn new(cap_pow2: usize) -> Self {
        Self {
            keys: vec![0; cap_pow2],
            stamps: vec![0; cap_pow2],
            cur_gen: 1,
            len: 0,
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.len = 0;
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.stamps.fill(0);
            self.cur_gen = 1;
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, key: u64) -> bool {
        if (self.len + 1) * 2 >= self.keys.len() {
            self.grow();
        }
        let mask = self.keys.len() - 1;
        let mut s = mix_u64(key) & mask;
        loop {
            if self.stamps[s] != self.cur_gen {
                self.stamps[s] = self.cur_gen;
                self.keys[s] = key;
                self.len += 1;
                return true;
            }
            if self.keys[s] == key {
                return false;
            }
            s = (s + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let mask = new_cap - 1;
        let mut nk = vec![0u64; new_cap];
        let mut ns = vec![0u32; new_cap];
        for i in 0..self.keys.len() {
            if self.stamps[i] == self.cur_gen {
                let k = self.keys[i];
                let mut s = mix_u64(k) & mask;
                while ns[s] == self.cur_gen {
                    s = (s + 1) & mask;
                }
                nk[s] = k;
                ns[s] = self.cur_gen;
            }
        }
        self.keys = nk;
        self.stamps = ns;
    }
}
