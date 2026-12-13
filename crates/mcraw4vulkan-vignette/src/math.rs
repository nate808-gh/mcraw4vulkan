use crate::{BAYER_CFA_PLANE_COUNT, VignetteCorrectionError};
use mcraw4vulkan_core::BayerPattern;

pub fn bayer_site_label(pattern: BayerPattern, x: usize, y: usize) -> &'static str {
    match (pattern, x & 1, y & 1) {
        (BayerPattern::Rggb, 0, 0) => "R",
        (BayerPattern::Rggb, 1, 0) => "G_r",
        (BayerPattern::Rggb, 0, 1) => "G_b",
        (BayerPattern::Rggb, 1, 1) => "B",
        (BayerPattern::Grbg, 0, 0) => "G_r",
        (BayerPattern::Grbg, 1, 0) => "R",
        (BayerPattern::Grbg, 0, 1) => "B",
        (BayerPattern::Grbg, 1, 1) => "G_b",
        (BayerPattern::Gbrg, 0, 0) => "G_b",
        (BayerPattern::Gbrg, 1, 0) => "B",
        (BayerPattern::Gbrg, 0, 1) => "R",
        (BayerPattern::Gbrg, 1, 1) => "G_r",
        (BayerPattern::Bggr, 0, 0) => "B",
        (BayerPattern::Bggr, 1, 0) => "G_b",
        (BayerPattern::Bggr, 0, 1) => "G_r",
        (BayerPattern::Bggr, 1, 1) => "R",
        _ => "unknown",
    }
}

pub(crate) fn validate_black_level(
    black_level: [f32; BAYER_CFA_PLANE_COUNT],
) -> Result<(), VignetteCorrectionError> {
    for (index, value) in black_level.into_iter().enumerate() {
        if !value.is_finite() || value < 0.0 {
            return Err(VignetteCorrectionError::InvalidBlackLevel { index, value });
        }
    }

    Ok(())
}
