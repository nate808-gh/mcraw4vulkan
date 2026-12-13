use mcraw4vulkan_core::{BayerPattern, FrameDimensions};
use mcraw4vulkan_mcrawcontainer::{ContainerMetadata, FrameMetadata};

use crate::lens_map::quantize_nonnegative_to_fixed;
use crate::math::validate_black_level;
use crate::{
    BAYER_CFA_PLANE_COUNT, PipeF32BayerCorrectionMode, PreparedFixedLensShadingMap,
    PreparedLensShadingMap, VignetteCoordinateMapping, VignetteCorrectionError,
    VignetteCorrectionMode, VignetteCorrectionPolicy, VignettePixelDomainFacts,
};

/// Build the immutable MotionCam correction facts consumed by the PIPE f32
/// Bayer preparation stage for one indexed frame.
///
/// This resolves only typed source metadata. It may quantize a present lens
/// map, but it never reads or decodes Bayer payload bytes.
pub fn motioncam_pipe_f32_bayer_facts<'a>(
    container: &ContainerMetadata,
    frame: &'a FrameMetadata,
    bayer_pattern: BayerPattern,
    mode: PipeF32BayerCorrectionMode,
) -> Result<FixedPointVignetteInputFacts<'a>, VignetteCorrectionError> {
    frame_facts(container, frame, bayer_pattern, mode, None)
}

/// Bind an operation's spatial choice to this frame's actual levels and coordinate domain.
pub fn motioncam_pipe_f32_bayer_facts_with_profile<'a>(
    container: &ContainerMetadata,
    frame: &'a FrameMetadata,
    bayer_pattern: BayerPattern,
    mode: PipeF32BayerCorrectionMode,
    geometry: mcraw4vulkan_core::ResolvedFrameGeometry,
    profile: Option<&'a crate::CustomVignetteProfile>,
) -> Result<FixedPointVignetteInputFacts<'a>, VignetteCorrectionError> {
    let profile = profile.filter(|_| mode == PipeF32BayerCorrectionMode::MotionCamSpatial);
    if let Some(profile) = profile {
        profile.validate_geometry(frame, bayer_pattern, geometry)?;
    }
    let facts = frame_facts(container, frame, bayer_pattern, mode, profile)?
        .with_resolved_geometry(geometry)?;
    if let Some(profile) = profile {
        profile.validate_coefficients(&facts)?;
    }
    Ok(facts)
}

fn frame_facts<'a>(
    container: &ContainerMetadata,
    frame: &'a FrameMetadata,
    bayer_pattern: BayerPattern,
    mode: PipeF32BayerCorrectionMode,
    profile: Option<&'a crate::CustomVignetteProfile>,
) -> Result<FixedPointVignetteInputFacts<'a>, VignetteCorrectionError> {
    let black = if let Some(values) = frame.dynamic_black_level {
        values.map(|value| value as f32)
    } else if let Some(level) = container.black_level {
        level.values.map(|value| value as f32)
    } else {
        return Err(VignetteCorrectionError::MissingSourceBlackLevel);
    };
    let white_f64 = if let Some(value) = frame.dynamic_white_level {
        value
    } else if let Some(level) = container.white_level {
        if !level
            .values
            .iter()
            .all(|value| (*value - level.values[0]).abs() <= 1e-6)
        {
            return Err(VignetteCorrectionError::NonuniformSourceWhiteLevel);
        }
        level.values[0]
    } else {
        return Err(VignetteCorrectionError::MissingSourceWhiteLevel);
    };
    if !white_f64.is_finite() || !(1.0..=f64::from(u16::MAX)).contains(&white_f64) {
        return Err(VignetteCorrectionError::InvalidSourceWhiteLevel { value: white_f64 });
    }
    let rounded_white = white_f64.round();
    if (rounded_white - white_f64).abs() > 1e-6 {
        return Err(VignetteCorrectionError::NonIntegerSourceWhiteLevel { value: white_f64 });
    }
    let white = rounded_white as u16;
    let input = VignetteCorrectionInputFacts::new(
        VignetteCorrectionMode::Enabled,
        VignetteCoordinateMapping::VisibleFrame,
        frame.dimensions,
        bayer_pattern,
        None,
        black,
        white,
    )?;
    let fixed_map = match (mode, profile) {
        (PipeF32BayerCorrectionMode::IdentitySpatialGain, _) => None,
        (PipeF32BayerCorrectionMode::MotionCamSpatial, Some(profile)) => Some(profile.prepared()),
        (PipeF32BayerCorrectionMode::MotionCamSpatial, None) => {
            Some(PreparedFixedLensShadingMap::from_typed_map(
                frame
                    .embedded_lens_shading_map()
                    .map_err(|e| VignetteCorrectionError::InvalidEmbeddedMap(e.to_owned()))?
                    .ok_or(VignetteCorrectionError::MotionCamSpatialMissingLensShadingMap)?,
            )?)
        }
    };
    FixedPointVignetteInputFacts::from_input_facts_with_fixed_map(&input, fixed_map)
}

// The gain grid uses sensor coordinates. Bayer plane and black-level selection
// continue to use the stored mosaic coordinates, also for binned frames.
fn map_coordinates(
    geometry: mcraw4vulkan_core::ResolvedFrameGeometry,
    spatial: bool,
) -> (FrameDimensions, [u32; 2], [u32; 2]) {
    if spatial {
        if let Some(r) = geometry.sensor_registration {
            return (r.full, r.origin, r.spacing);
        }
    }
    (geometry.declared, geometry.origin, [1, 1])
}

fn validate_map_coordinates(
    image: FrameDimensions,
    domain: FrameDimensions,
    origin: [u32; 2],
    spacing: [u32; 2],
) -> Result<(), VignetteCorrectionError> {
    let fits = |n: u32, limit: u32, start: u32, step: u32| {
        n > 0 && step > 0 && u64::from(start) + u64::from(n) * u64::from(step) <= u64::from(limit)
    };
    if fits(image.width, domain.width, origin[0], spacing[0])
        && fits(image.height, domain.height, origin[1], spacing[1])
    {
        Ok(())
    } else {
        Err(VignetteCorrectionError::InvalidFrameDimensions { dimensions: image })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VignetteCorrectionInputFacts<'a> {
    pub normalization_dimensions: FrameDimensions,
    pub source_origin: [u32; 2],
    pub source_spacing: [u32; 2],
    pub layout_identity: [u32; 4],
    pub mode: VignetteCorrectionMode,
    pub correction_policy: VignetteCorrectionPolicy,
    pub coordinate_mapping: VignetteCoordinateMapping,
    pub frame_dimensions: FrameDimensions,
    pub bayer_pattern: BayerPattern,
    pub lens_shading_map: Option<&'a PreparedLensShadingMap<'a>>,
    pub input_black_level: [f32; BAYER_CFA_PLANE_COUNT],
    pub output_white_level: u16,
    pub pixel_domain: VignettePixelDomainFacts,
}

#[derive(Debug, Clone, Copy)]
pub struct VignetteCorrectionInputConfig<'a> {
    pub mode: VignetteCorrectionMode,
    pub correction_policy: VignetteCorrectionPolicy,
    pub coordinate_mapping: VignetteCoordinateMapping,
    pub frame_dimensions: FrameDimensions,
    pub bayer_pattern: BayerPattern,
    pub lens_shading_map: Option<&'a PreparedLensShadingMap<'a>>,
    pub input_black_level: [f32; BAYER_CFA_PLANE_COUNT],
    pub output_white_level: u16,
}

impl<'a> VignetteCorrectionInputFacts<'a> {
    pub(crate) fn validate_coordinates(&self) -> Result<(), VignetteCorrectionError> {
        validate_map_coordinates(
            self.frame_dimensions,
            self.normalization_dimensions,
            self.source_origin,
            self.source_spacing,
        )
    }

    pub fn with_resolved_geometry(
        mut self,
        geometry: mcraw4vulkan_core::ResolvedFrameGeometry,
    ) -> Result<Self, VignetteCorrectionError> {
        if self.frame_dimensions != geometry.declared
            || geometry.origin != [0, 0]
            || geometry.effective.width == 0
            || geometry.effective.height == 0
            || geometry.effective.width > geometry.declared.width
            || geometry.effective.height > geometry.declared.height
        {
            return Err(VignetteCorrectionError::InvalidFrameDimensions {
                dimensions: geometry.effective,
            });
        }
        self.frame_dimensions = geometry.effective;
        (
            self.normalization_dimensions,
            self.source_origin,
            self.source_spacing,
        ) = map_coordinates(geometry, self.lens_shading_map.is_some());
        self.validate_coordinates()?;
        self.layout_identity = geometry.layout_guess.map_or([0; 4], |g| {
            [
                g.policy_version,
                g.extraction.width,
                g.extraction.height,
                g.scene_pitch,
            ]
        });
        Ok(self)
    }

    pub fn new(
        mode: VignetteCorrectionMode,
        coordinate_mapping: VignetteCoordinateMapping,
        frame_dimensions: FrameDimensions,
        bayer_pattern: BayerPattern,
        lens_shading_map: Option<&'a PreparedLensShadingMap<'a>>,
        input_black_level: [f32; BAYER_CFA_PLANE_COUNT],
        output_white_level: u16,
    ) -> Result<Self, VignetteCorrectionError> {
        Self::new_with_policy(VignetteCorrectionInputConfig {
            mode,
            correction_policy: VignetteCorrectionPolicy::default(),
            coordinate_mapping,
            frame_dimensions,
            bayer_pattern,
            lens_shading_map,
            input_black_level,
            output_white_level,
        })
    }

    pub fn new_with_policy(
        config: VignetteCorrectionInputConfig<'a>,
    ) -> Result<Self, VignetteCorrectionError> {
        let VignetteCorrectionInputConfig {
            mode,
            correction_policy,
            coordinate_mapping,
            frame_dimensions,
            bayer_pattern,
            lens_shading_map,
            input_black_level,
            output_white_level,
        } = config;

        validate_black_level(input_black_level)?;

        let pixel_domain =
            VignettePixelDomainFacts::from_source_levels(input_black_level, output_white_level);

        Ok(Self {
            normalization_dimensions: frame_dimensions,
            source_origin: [0, 0],
            source_spacing: [1, 1],
            layout_identity: [0; 4],
            mode,
            correction_policy,
            coordinate_mapping,
            frame_dimensions,
            bayer_pattern,
            lens_shading_map,
            input_black_level,
            output_white_level,
            pixel_domain,
        })
    }

    pub fn output_black_level(&self) -> [f32; BAYER_CFA_PLANE_COUNT] {
        match self.mode {
            VignetteCorrectionMode::Enabled => [0.0; BAYER_CFA_PLANE_COUNT],
            VignetteCorrectionMode::Disabled => self.input_black_level,
        }
    }
}

// Fixed facts own quantized map and black-level values, making them the common
// rounding inputs for CPU and GPU correction.
#[derive(Debug, Clone)]
pub struct FixedPointVignetteInputFacts<'a> {
    pub normalization_dimensions: FrameDimensions,
    pub source_origin: [u32; 2],
    pub source_spacing: [u32; 2],
    pub layout_identity: [u32; 4],
    pub mode: VignetteCorrectionMode,
    pub correction_policy: VignetteCorrectionPolicy,
    pub coordinate_mapping: VignetteCoordinateMapping,
    pub frame_dimensions: FrameDimensions,
    pub bayer_pattern: BayerPattern,
    pub lens_shading_map: Option<PreparedFixedLensShadingMap<'a>>,
    pub input_black_level: [f32; BAYER_CFA_PLANE_COUNT],
    pub input_black_level_q: [i64; BAYER_CFA_PLANE_COUNT],
    pub output_white_level: u16,
    pub pixel_domain: VignettePixelDomainFacts,
}

impl<'a> FixedPointVignetteInputFacts<'a> {
    pub(crate) fn validate_coordinates(&self) -> Result<(), VignetteCorrectionError> {
        validate_map_coordinates(
            self.frame_dimensions,
            self.normalization_dimensions,
            self.source_origin,
            self.source_spacing,
        )
    }

    pub fn with_resolved_geometry(
        mut self,
        geometry: mcraw4vulkan_core::ResolvedFrameGeometry,
    ) -> Result<Self, VignetteCorrectionError> {
        if self.frame_dimensions != geometry.declared
            || geometry.origin != [0, 0]
            || geometry.effective.width == 0
            || geometry.effective.height == 0
            || geometry.effective.width > geometry.declared.width
            || geometry.effective.height > geometry.declared.height
        {
            return Err(VignetteCorrectionError::InvalidFrameDimensions {
                dimensions: geometry.effective,
            });
        }
        self.frame_dimensions = geometry.effective;
        (
            self.normalization_dimensions,
            self.source_origin,
            self.source_spacing,
        ) = map_coordinates(geometry, self.lens_shading_map.is_some());
        self.validate_coordinates()?;
        self.layout_identity = geometry.layout_guess.map_or([0; 4], |g| {
            [
                g.policy_version,
                g.extraction.width,
                g.extraction.height,
                g.scene_pitch,
            ]
        });
        Ok(self)
    }

    pub fn from_input_facts_with_fixed_map(
        facts: &VignetteCorrectionInputFacts<'_>,
        lens_shading_map: Option<PreparedFixedLensShadingMap<'a>>,
    ) -> Result<Self, VignetteCorrectionError> {
        let mut input_black_level_q = [0_i64; BAYER_CFA_PLANE_COUNT];
        for (index, value) in facts.input_black_level.into_iter().enumerate() {
            input_black_level_q[index] = quantize_nonnegative_to_fixed(value)
                .ok_or(VignetteCorrectionError::FixedPointBlackLevelOverflow { index, value })?;
        }

        Ok(Self {
            normalization_dimensions: facts.normalization_dimensions,
            source_origin: facts.source_origin,
            source_spacing: facts.source_spacing,
            layout_identity: facts.layout_identity,
            mode: facts.mode,
            correction_policy: facts.correction_policy,
            coordinate_mapping: facts.coordinate_mapping,
            frame_dimensions: facts.frame_dimensions,
            bayer_pattern: facts.bayer_pattern,
            lens_shading_map,
            input_black_level: facts.input_black_level,
            input_black_level_q,
            output_white_level: facts.output_white_level,
            pixel_domain: facts.pixel_domain,
        })
    }

    pub fn output_black_level(&self) -> [f32; BAYER_CFA_PLANE_COUNT] {
        match self.mode {
            VignetteCorrectionMode::Enabled => [0.0; BAYER_CFA_PLANE_COUNT],
            VignetteCorrectionMode::Disabled => self.input_black_level,
        }
    }
}
