mod custom_profile;
mod error;
mod gain_map;
mod gpu;
mod lens_map;
mod math;
mod metadata;
mod pipe_f32_bayer;
mod policy;
mod shader;

pub use custom_profile::CustomVignetteProfile;
pub use error::VignetteCorrectionError;
pub use gain_map::{
    CompactSpatialMapFingerprint, GainConversionFingerprint, VignetteGainMapFingerprint,
};
pub use gpu::{
    GpuUploadedFullResolutionGainMap, GpuVignetteCorrectionDispatch, GpuVignetteCorrectionOutput,
    GpuVignetteCorrectionParams, GpuVignetteCorrectionStats, GpuVignetteCorrector,
    GpuVignetteGainMapUpload, GpuVignetteGainMapUploadTimings, GpuVignettePackedU16DispatchInput,
};
pub use lens_map::{
    LensShadingMap, PreparedFixedLensShadingMap, PreparedLensShadingMap,
    lens_shading_map_for_policy, prepare_fixed_lens_shading_map, prepare_lens_shading_map,
    validate_bayer_lens_shading_map,
};
pub use math::bayer_site_label;
pub use metadata::{
    FixedPointVignetteInputFacts, VignetteCorrectionInputConfig, VignetteCorrectionInputFacts,
    motioncam_pipe_f32_bayer_facts, motioncam_pipe_f32_bayer_facts_with_profile,
};
pub use pipe_f32_bayer::{
    GpuCorrectedF32BayerView, GpuPipeF32BayerDispatch, GpuPipeF32BayerDispatchStats,
    GpuPipeF32BayerPrepareInput, GpuPipeF32BayerStage, PipeF32BayerCorrectionFingerprint,
    PipeF32BayerCorrectionMode, PipeF32BayerError, PipeF32BayerNumericDomain,
};
pub use policy::{
    FixedPointVignettePolicy, MOTIONCAM_PIXEL_GAIN_LINEAR_STRENGTH,
    MOTIONCAM_PIXEL_SAMPLE_LIMIT_MULTIPLIER, VIGNETTE_GAIN_FRACTIONAL_BITS, VIGNETTE_GAIN_SCALE,
    VignetteCoordinateMapping, VignetteCorrectionMode, VignetteCorrectionOptions,
    VignetteCorrectionPolicy, VignettePixelDomainFacts, corrected_white_tag_for_source_white,
    sample_limit_for_corrected_white_tag,
};
pub use shader::{
    PIPE_CORRECT_BAYER_F32_WGSL, PIPE_CORRECT_BAYER_F32_WORKGROUP_SIZE,
    VIGNETTE_CORRECT_PACKED_U16_WGSL, VIGNETTE_CORRECT_WORKGROUP_SIZE,
    VIGNETTE_PACKED_U16_BYTES_PER_WORD, VIGNETTE_PACKED_U16_SAMPLES_PER_WORD,
};

pub(crate) const BAYER_CFA_PLANE_COUNT: usize = 4;
