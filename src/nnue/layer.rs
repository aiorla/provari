//! The first layer as the dense layers and the provability model read it:
//! 1024 values, the side to move's half first, with the chunks of four that
//! are not all zero.

/// The first layer's values, both sides'.
pub(super) const LAYER: usize = 1024;
/// The first layer in chunks of four outputs, the unit the dense layers skip
/// when it is all zero.
const CHUNKS: usize = LAYER / 4;

/// The first layer as the dense layers read it, with the chunks of four of
/// its outputs that are not all zero: most are, and the first dense layer and
/// the provability model read only the others. The chunks are listed in
/// order, those at even indices apart from those at odd ones, as the model
/// sums them apart.
#[repr(C, align(64))]
pub struct Transformed {
    pub values: [u8; LAYER],
    pub(super) chunks: [[u16; CHUNKS / 2]; 2],
    pub(super) counts: [usize; 2],
}

impl Default for Transformed {
    fn default() -> Transformed {
        Transformed {
            values: [0; LAYER],
            chunks: [[0; CHUNKS / 2]; 2],
            counts: [0; 2],
        }
    }
}

impl Transformed {
    /// The nonzero chunks at even indices and at odd ones, each in order.
    pub fn nonzero(&self) -> [&[u16]; 2] {
        [
            &self.chunks[0][..self.counts[0]],
            &self.chunks[1][..self.counts[1]],
        ]
    }

    /// Lists the nonzero chunks of `values`, which a network writes: eight
    /// chunks at a time.
    #[cfg(test)]
    pub(super) fn list(&mut self) {
        self.list_half::<LAYER>();
    }

    /// Lists the nonzero chunks of a network with `H` first-layer values a
    /// side (so each side's active outputs sit in the first `H / 2` bytes of
    /// its 512-byte half, with the rest zero).
    #[cfg(any(test, not(target_arch = "aarch64")))]
    pub(super) fn list_half<const H: usize>(&mut self) {
        const { assert!(H.is_multiple_of(64) && H <= LAYER) };
        #[cfg(target_arch = "aarch64")]
        self.list_neon::<H>();
        #[cfg(target_feature = "simd128")]
        simd128::list::<H>(self);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            unsafe { avx2::list::<H>(self) };
            return;
        }
        #[cfg(not(any(target_arch = "aarch64", target_feature = "simd128")))]
        self.list_portable::<H>();
    }

    #[cfg_attr(
        any(target_arch = "aarch64", target_feature = "simd128"),
        allow(dead_code)
    )]
    fn list_portable<const H: usize>(&mut self) {
        self.counts = [0; 2];
        let chunks = self.values.as_chunks::<4>().0;
        let per_side = H / 8;
        let half_chunks = CHUNKS / 2;
        for start in [0, half_chunks] {
            for (index, chunk) in chunks.iter().enumerate().skip(start).take(per_side) {
                let parity = index % 2;
                self.chunks[parity][self.counts[parity]] = index as u16;
                self.counts[parity] += usize::from(u32::from_ne_bytes(*chunk) != 0);
            }
        }
    }

    /// `list_half` with NEON, 32 outputs at a time: their eight chunks'
    /// nonzero bits looked up as indices.
    #[cfg(all(test, target_arch = "aarch64"))]
    fn list_neon<const H: usize>(&mut self) {
        use std::arch::aarch64::{
            vadd_u16, vaddvq_u32, vandq_u32, vdup_n_u16, vld1_u16, vld1q_u8, vld1q_u32, vorrq_u32,
            vreinterpretq_u32_u8, vst1_u16, vtstq_u32,
        };
        let mut counts = [0; 2];
        let per_side = H / 64;
        let half_groups = LAYER / 64;
        // SAFETY: every aarch64 processor has NEON. The loads read 32 bytes
        // inside `values`, and the stores write four indices inside each
        // list of `chunks`: before a group's indices are written, at most
        // four per earlier group are, so at most CHUNKS / 2 - 4.
        unsafe {
            let low = vld1q_u32([1, 2, 4, 8].as_ptr());
            let high = vld1q_u32([16, 32, 64, 128].as_ptr());
            for start in [0, half_groups] {
                for group in start..start + per_side {
                    let values = self.values.as_ptr().add(group * 32);
                    let first = vreinterpretq_u32_u8(vld1q_u8(values));
                    let second = vreinterpretq_u32_u8(vld1q_u8(values.add(16)));
                    let bits = vorrq_u32(
                        vandq_u32(vtstq_u32(first, first), low),
                        vandq_u32(vtstq_u32(second, second), high),
                    );
                    let byte = vaddvq_u32(bits) as usize;
                    let base = vdup_n_u16((group * 8) as u16);
                    for (parity, count) in counts.iter_mut().enumerate() {
                        let indices = vadd_u16(vld1_u16(SET_BITS[byte][parity].as_ptr()), base);
                        vst1_u16(self.chunks[parity].as_mut_ptr().add(*count), indices);
                        *count += usize::from(SET_COUNTS[byte][parity]);
                    }
                }
            }
        }
        self.counts = counts;
    }
}

/// For each byte, how many of its even bits and of its odd bits are set.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_feature = "simd128"
))]
pub(super) static SET_COUNTS: [[u8; 2]; 256] = {
    let mut table = [[0; 2]; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = [
            (byte & 0x55).count_ones() as u8,
            (byte & 0xaa).count_ones() as u8,
        ];
        byte += 1;
    }
    table
};

/// For each byte, the positions of its set bits, the even ones then the odd
/// ones, in order.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_feature = "simd128"
))]
pub(super) static SET_BITS: [[[u16; 4]; 2]; 256] = {
    let mut table = [[[0; 4]; 2]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut counts = [0; 2];
        let mut bit = 0;
        while bit < 8 {
            if byte & (1 << bit) != 0 {
                table[byte][bit % 2][counts[bit % 2]] = bit as u16;
                counts[bit % 2] += 1;
            }
            bit += 1;
        }
        byte += 1;
    }
    table
};

/// The listing with AVX2, for x86-64 processors that have it, chosen at run
/// time: what NEON does on aarch64.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        _mm_add_epi16, _mm_loadl_epi64, _mm_set1_epi16, _mm_storel_epi64, _mm256_castsi256_ps,
        _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps, _mm256_setzero_si256,
    };

    use super::{LAYER, SET_BITS, SET_COUNTS, Transformed};

    /// `Transformed::list`, 32 outputs at a time: their eight chunks' nonzero
    /// bits looked up as indices.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn list<const H: usize>(transformed: &mut Transformed) {
        let mut counts = [0; 2];
        let zero = _mm256_setzero_si256();
        let per_side = H / 64;
        let half_groups = LAYER / 64;
        for start in [0, half_groups] {
            for group in start..start + per_side {
                // SAFETY: the load reads 32 bytes inside `values`, and the
                // stores write four indices inside each list of `chunks`:
                // before a group's indices are written, at most four per
                // earlier group are, so at most CHUNKS / 2 - 4.
                unsafe {
                    let values = transformed.values.as_ptr().add(group * 32);
                    let zeros = _mm256_cmpeq_epi32(_mm256_loadu_si256(values.cast()), zero);
                    let byte = !_mm256_movemask_ps(_mm256_castsi256_ps(zeros)) as usize & 0xff;
                    let base = _mm_set1_epi16((group * 8) as i16);
                    for (parity, count) in counts.iter_mut().enumerate() {
                        let bits = _mm_loadl_epi64(SET_BITS[byte][parity].as_ptr().cast());
                        let at = transformed.chunks[parity].as_mut_ptr().add(*count);
                        _mm_storel_epi64(at.cast(), _mm_add_epi16(bits, base));
                        *count += usize::from(SET_COUNTS[byte][parity]);
                    }
                }
            }
        }
        transformed.counts = counts;
    }
}

/// The listing with WebAssembly's 128-bit SIMD, for the browser build: what
/// NEON does on aarch64.
#[cfg(target_feature = "simd128")]
mod simd128 {
    use std::arch::wasm32::{
        i32x4_bitmask, i32x4_ne, i32x4_splat, u16x8_add, u16x8_splat, v128_load, v128_load64_zero,
        v128_store64_lane,
    };

    use super::{LAYER, SET_BITS, SET_COUNTS, Transformed};

    /// `Transformed::list_half`, 32 outputs at a time: their eight chunks'
    /// nonzero bits looked up as indices.
    pub fn list<const H: usize>(transformed: &mut Transformed) {
        let mut counts = [0; 2];
        let zero = i32x4_splat(0);
        let per_side = H / 64;
        let half_groups = LAYER / 64;
        for start in [0, half_groups] {
            for group in start..start + per_side {
                // SAFETY: the loads read 32 bytes inside `values`, and the
                // stores write four indices inside each list of `chunks`:
                // before a group's indices are written, at most four per
                // earlier group are, so at most CHUNKS / 2 - 4.
                unsafe {
                    let values = transformed.values.as_ptr().add(group * 32);
                    let first = v128_load(values.cast());
                    let second = v128_load(values.add(16).cast());
                    let byte = i32x4_bitmask(i32x4_ne(first, zero))
                        | i32x4_bitmask(i32x4_ne(second, zero)) << 4;
                    let byte = usize::from(byte);
                    let base = u16x8_splat((group * 8) as u16);
                    for (parity, count) in counts.iter_mut().enumerate() {
                        let bits = v128_load64_zero(SET_BITS[byte][parity].as_ptr().cast());
                        let at = transformed.chunks[parity].as_mut_ptr().add(*count);
                        v128_store64_lane::<0>(u16x8_add(bits, base), at.cast());
                        *count += usize::from(SET_COUNTS[byte][parity]);
                    }
                }
            }
        }
        transformed.counts = counts;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{CHUNKS, Transformed};

    /// A xorshift generator for test inputs.
    pub(crate) struct Random(pub(crate) u64);

    impl Random {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A first layer like a network's, mostly zero, with a share `zeros`
        /// of whole chunks of four zero.
        pub(crate) fn layer(&mut self, zeros: u64) -> Transformed {
            let mut layer = Transformed::default();
            for chunk in layer.values.as_chunks_mut::<4>().0 {
                let dead = self.next() % 100 < zeros;
                for value in chunk {
                    *value = match self.next() % 8 {
                        _ if dead => 0,
                        0..=2 => 0,
                        3 => (self.next() % 128) as u8,
                        4 => 127,
                        _ => (self.next() % 10) as u8,
                    };
                }
            }
            layer.list();
            layer
        }
    }

    /// The nonzero chunks, from the processor's vectors and from the plain
    /// code, against the definition.
    #[test]
    fn lists_as_defined() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for trial in 0..2000 {
            let layer = random.layer(trial % 101);
            for (parity, listed) in layer.nonzero().into_iter().enumerate() {
                let nonzero: Vec<u16> = (0..CHUNKS as u16)
                    .filter(|&chunk| usize::from(chunk) % 2 == parity)
                    .filter(|&chunk| layer.values[usize::from(chunk) * 4..][..4] != [0; 4])
                    .collect();
                assert_eq!(listed, nonzero.as_slice());
            }
            let mut portable = Transformed {
                values: layer.values,
                ..Default::default()
            };
            portable.list_portable::<{ super::LAYER }>();
            assert_eq!(portable.nonzero(), layer.nonzero());
        }
        for half in [256usize, 384, 512, 1024] {
            let mut layer = random.layer(75);
            layer.values[half / 2..512].fill(0);
            layer.values[512 + half / 2..1024].fill(0);
            let mut full = Transformed {
                values: layer.values,
                ..Default::default()
            };
            full.list();
            let mut pruned = Transformed {
                values: layer.values,
                ..Default::default()
            };
            match half {
                256 => pruned.list_half::<256>(),
                384 => pruned.list_half::<384>(),
                512 => pruned.list_half::<512>(),
                _ => pruned.list_half::<1024>(),
            }
            assert_eq!(pruned.nonzero(), full.nonzero(), "half={half}");
        }
    }
}
