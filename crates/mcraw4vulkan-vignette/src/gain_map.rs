use crate::{
    FixedPointVignetteInputFacts, MOTIONCAM_PIXEL_GAIN_LINEAR_STRENGTH,
    VIGNETTE_GAIN_FRACTIONAL_BITS, VIGNETTE_GAIN_SCALE, VignetteCoordinateMapping,
    VignetteCorrectionError, VignetteCorrectionMode, VignetteCorrectionPolicy,
};
use mcraw4vulkan_core::BayerPattern;

// The full fingerprint covers every value that affects final per-pixel gains.
// Split spatial/conversion fingerprints allow the GPU to retain map bytes when
// only source-domain conversion changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VignetteGainMapFingerprint {
    high: u64,
    low: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CompactSpatialMapFingerprint {
    high: u64,
    low: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GainConversionFingerprint {
    high: u64,
    low: u64,
}

impl CompactSpatialMapFingerprint {
    /// Stable typed words for higher-level context serialization.
    pub const fn words(self) -> [u64; 2] {
        [self.high, self.low]
    }
}

impl GainConversionFingerprint {
    /// Stable typed words for higher-level context serialization.
    pub const fn words(self) -> [u64; 2] {
        [self.high, self.low]
    }
}

impl VignetteGainMapFingerprint {
    pub fn from_fixed_facts(
        facts: &FixedPointVignetteInputFacts<'_>,
    ) -> Result<Self, VignetteCorrectionError> {
        let prepared_map = facts
            .lens_shading_map
            .as_ref()
            .ok_or(VignetteCorrectionError::MissingLensShadingMap)?;
        let mut hash = StableVignetteHash::new();

        hash.write_bytes(b"mcraw4vulkan:vignette-full-res-gain:v2");
        hash.write_u32(facts.frame_dimensions.width);
        hash.write_u32(facts.frame_dimensions.height);
        hash.write_u32(facts.normalization_dimensions.width);
        hash.write_u32(facts.normalization_dimensions.height);
        hash.write_u32(facts.source_origin[0]);
        hash.write_u32(facts.source_origin[1]);
        if facts.source_spacing != [1, 1] {
            hash.write_bytes(b"SensorSpacing");
            hash.write_u32(facts.source_spacing[0]);
            hash.write_u32(facts.source_spacing[1]);
        }
        if facts.layout_identity != [0; 4] {
            for word in facts.layout_identity {
                hash.write_u32(word);
            }
        }
        hash.write_u8(vignette_mode_tag(facts.mode));
        hash.write_u8(vignette_policy_tag(facts.correction_policy));
        hash.write_u8(coordinate_mapping_tag(facts.coordinate_mapping));
        hash.write_u8(bayer_pattern_tag(facts.bayer_pattern));
        hash.write_usize(prepared_map.width());
        hash.write_usize(prepared_map.height());
        hash.write_usize(prepared_map.plane_count());
        hash.write_u32(prepared_map.policy().fractional_bits);
        hash.write_i64(prepared_map.policy().gain_scale);
        hash.write_u8(vignette_policy_tag(prepared_map.correction_policy()));
        hash.write_u32(VIGNETTE_GAIN_FRACTIONAL_BITS);
        hash.write_i64(VIGNETTE_GAIN_SCALE);
        hash.write_f32(MOTIONCAM_PIXEL_GAIN_LINEAR_STRENGTH);

        for value in facts.input_black_level {
            hash.write_f32(value);
        }
        for value in facts.input_black_level_q {
            hash.write_i64(value);
        }
        hash.write_u16(facts.output_white_level);
        for value in facts.pixel_domain.source_black_storage {
            hash.write_f32(value);
        }
        hash.write_u16(facts.pixel_domain.source_white_storage);
        hash.write_u16(facts.pixel_domain.corrected_white_tag);
        hash.write_f32(facts.pixel_domain.source_to_corrected_scale);
        hash.write_u16(facts.pixel_domain.sample_limit);

        for plane_index in 0..prepared_map.plane_count() {
            let plane = prepared_map.plane_q(plane_index)?;
            hash.write_usize(plane.len());
            for value in plane {
                hash.write_i64(*value);
            }
        }

        Ok(hash.finish())
    }

    pub fn high(self) -> u64 {
        self.high
    }

    pub fn low(self) -> u64 {
        self.low
    }
}

impl CompactSpatialMapFingerprint {
    pub fn from_fixed_facts(
        facts: &FixedPointVignetteInputFacts<'_>,
    ) -> Result<Self, VignetteCorrectionError> {
        let prepared_map = facts
            .lens_shading_map
            .as_ref()
            .ok_or(VignetteCorrectionError::MissingLensShadingMap)?;
        let mut hash = StableVignetteHash::new();

        hash.write_bytes(b"mcraw4vulkan:vignette-compact-spatial:v1");
        hash.write_u8(coordinate_mapping_tag(facts.coordinate_mapping));
        hash.write_usize(prepared_map.width());
        hash.write_usize(prepared_map.height());
        hash.write_usize(prepared_map.plane_count());
        hash.write_u32(prepared_map.policy().fractional_bits);
        hash.write_i64(prepared_map.policy().gain_scale);
        hash.write_u8(vignette_policy_tag(prepared_map.correction_policy()));

        for plane_index in 0..prepared_map.plane_count() {
            let plane = prepared_map.plane_q(plane_index)?;
            hash.write_usize(plane.len());
            for value in plane {
                hash.write_i64(*value);
            }
        }

        let (high, low) = hash.finish_parts();
        Ok(Self { high, low })
    }

    pub fn high(self) -> u64 {
        self.high
    }

    pub fn low(self) -> u64 {
        self.low
    }
}

impl GainConversionFingerprint {
    pub fn from_fixed_facts(
        facts: &FixedPointVignetteInputFacts<'_>,
    ) -> Result<Self, VignetteCorrectionError> {
        let mut hash = StableVignetteHash::new();

        hash.write_bytes(b"mcraw4vulkan:vignette-gain-conversion:v1");
        hash.write_u8(vignette_policy_tag(facts.correction_policy));
        hash.write_u32(VIGNETTE_GAIN_FRACTIONAL_BITS);
        hash.write_i64(VIGNETTE_GAIN_SCALE);
        match facts.correction_policy {
            VignetteCorrectionPolicy::MotionCamCompatiblePixelDomainV1 => {
                hash.write_f32(MOTIONCAM_PIXEL_GAIN_LINEAR_STRENGTH);
                hash.write_f32(facts.pixel_domain.source_to_corrected_scale);
            }
            VignetteCorrectionPolicy::LumaPlane0 => {}
        }

        let (high, low) = hash.finish_parts();
        Ok(Self { high, low })
    }

    pub fn high(self) -> u64 {
        self.high
    }

    pub fn low(self) -> u64 {
        self.low
    }
}

pub(crate) fn motioncam_compatible_gain_q16_from_raw_gain_q(
    gain_q: i64,
    facts: &FixedPointVignetteInputFacts<'_>,
    x: usize,
    y: usize,
) -> Result<i64, VignetteCorrectionError> {
    let gain = gain_q as f64 / VIGNETTE_GAIN_SCALE as f64;
    let compressed_gain =
        1.0 + f64::from(MOTIONCAM_PIXEL_GAIN_LINEAR_STRENGTH) * (gain - 1.0).max(0.0);
    let final_gain = f64::from(facts.pixel_domain.source_to_corrected_scale) * compressed_gain;
    let gain_q16 = (final_gain.max(0.0) * VIGNETTE_GAIN_SCALE as f64).round();
    if !gain_q16.is_finite() || gain_q16 < 0.0 || gain_q16 > i64::MAX as f64 {
        return Err(VignetteCorrectionError::FullResolutionGainMapGainOverflow {
            x,
            y,
            value: i64::MAX,
        });
    }

    Ok(gain_q16 as i64)
}

#[derive(Debug, Clone, Copy)]
struct StableVignetteHash {
    high: u64,
    low: u64,
}

impl StableVignetteHash {
    const HIGH_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const LOW_OFFSET: u64 = 0x8422_2325_cbf2_9ce4;
    const HIGH_PRIME: u64 = 0x0000_0100_0000_01b3;
    const LOW_PRIME: u64 = 0x0000_0100_0000_01b5;

    fn new() -> Self {
        Self {
            high: Self::HIGH_OFFSET,
            low: Self::LOW_OFFSET,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.high ^= u64::from(*byte);
            self.high = self.high.wrapping_mul(Self::HIGH_PRIME);
            self.low ^= u64::from(*byte).rotate_left(1);
            self.low = self.low.wrapping_mul(Self::LOW_PRIME);
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write_bytes(&[value]);
    }

    fn write_u16(&mut self, value: u16) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_u32(&mut self, value: u32) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_i64(&mut self, value: i64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(u64::try_from(value).unwrap_or(u64::MAX));
    }

    fn write_f32(&mut self, value: f32) {
        self.write_u32(value.to_bits());
    }

    fn finish(self) -> VignetteGainMapFingerprint {
        VignetteGainMapFingerprint {
            high: self.high,
            low: self.low,
        }
    }

    fn finish_parts(self) -> (u64, u64) {
        (self.high, self.low)
    }
}

fn vignette_mode_tag(mode: VignetteCorrectionMode) -> u8 {
    match mode {
        VignetteCorrectionMode::Disabled => 0,
        VignetteCorrectionMode::Enabled => 1,
    }
}

fn vignette_policy_tag(policy: VignetteCorrectionPolicy) -> u8 {
    match policy {
        VignetteCorrectionPolicy::MotionCamCompatiblePixelDomainV1 => 0,
        VignetteCorrectionPolicy::LumaPlane0 => 1,
    }
}

fn coordinate_mapping_tag(mapping: VignetteCoordinateMapping) -> u8 {
    match mapping {
        VignetteCoordinateMapping::VisibleFrame => 0,
    }
}

fn bayer_pattern_tag(pattern: BayerPattern) -> u8 {
    match pattern {
        BayerPattern::Rggb => 0,
        BayerPattern::Bggr => 1,
        BayerPattern::Grbg => 2,
        BayerPattern::Gbrg => 3,
    }
}
