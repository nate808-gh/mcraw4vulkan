//! A user-selected spatial map is captured once, independently of frame-specific levels.
use std::{
    fmt,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use mcraw4vulkan_core::{BayerPattern, FrameDimensions, ResolvedFrameGeometry};
use mcraw4vulkan_mcrawcontainer::FrameMetadata;
use serde::Deserialize;

use crate::gain_map::motioncam_compatible_gain_q16_from_raw_gain_q;
use crate::{
    FixedPointVignetteInputFacts, LensShadingMap, MOTIONCAM_PIXEL_GAIN_LINEAR_STRENGTH,
    PreparedFixedLensShadingMap, VIGNETTE_GAIN_SCALE, VignetteCorrectionError,
};

const MAX_PROFILE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProfileFile {
    #[serde(rename = "type")]
    kind: String,
    version: u32,
    lens_shading_map_width: u32,
    lens_shading_map_height: u32,
    lens_shading_map: [Vec<f64>; 4],
    sensor_arrangement: String,
    source_width: u32,
    source_height: u32,
    source_original_width: u32,
    source_original_height: u32,
}

struct ProfileData {
    path: PathBuf,
    json: Vec<u8>,
    source: FrameDimensions,
    original: FrameDimensions,
    pattern: BayerPattern,
    identical_planes: bool,
    map: LensShadingMap,
    quantized: Vec<Vec<i64>>,
    max_q: i64,
}

#[derive(Clone)]
pub struct CustomVignetteProfile(Arc<ProfileData>);

impl fmt::Debug for CustomVignetteProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomVignetteProfile")
            .field("path", &self.0.path)
            .field("source", &self.0.source)
            .finish_non_exhaustive()
    }
}

impl PartialEq for CustomVignetteProfile {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.path == other.0.path && self.0.json == other.0.json)
    }
}
impl Eq for CustomVignetteProfile {}

impl CustomVignetteProfile {
    /// An inactive selection performs no file I/O, including metadata lookups.
    pub fn admit(
        enabled: bool,
        path: Option<&Path>,
    ) -> Result<Option<Self>, VignetteCorrectionError> {
        let Some(path) = path.filter(|_| enabled) else {
            return Ok(None);
        };
        let error = |e: std::io::Error| {
            VignetteCorrectionError::InvalidCustomProfile(format!("{}: {e}", path.display()))
        };
        let mut bytes = Vec::new();
        let file = File::open(path).map_err(error)?;
        file.take(MAX_PROFILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(error)?;
        if bytes.len() as u64 > MAX_PROFILE_BYTES {
            return Err(VignetteCorrectionError::InvalidCustomProfile(format!(
                "{} exceeds the 64 MiB profile limit",
                path.display()
            )));
        }
        Self::parse(path, bytes).map(Some).map_err(|e| {
            VignetteCorrectionError::InvalidCustomProfile(format!("{}: {e}", path.display()))
        })
    }

    fn parse(path: &Path, json: Vec<u8>) -> Result<Self, String> {
        let doc: ProfileFile = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
        if doc.kind != "motioncam.vignetteProfile" || doc.version != 1 {
            return Err("expected motioncam.vignetteProfile version 1".into());
        }
        let source = FrameDimensions {
            width: doc.source_width,
            height: doc.source_height,
        };
        let original = FrameDimensions {
            width: doc.source_original_width,
            height: doc.source_original_height,
        };
        if source.width == 0
            || source.height == 0
            || source.width > original.width
            || source.height > original.height
        {
            return Err("invalid source/original raster dimensions".into());
        }
        let pattern = match doc.sensor_arrangement.to_ascii_lowercase().as_str() {
            "rggb" => BayerPattern::Rggb,
            "bggr" => BayerPattern::Bggr,
            "grbg" => BayerPattern::Grbg,
            "gbrg" => BayerPattern::Gbrg,
            _ => return Err("unsupported sensorArrangement".into()),
        };
        let (w, h) = (doc.lens_shading_map_width, doc.lens_shading_map_height);
        let count = w
            .checked_mul(h)
            .filter(|&n| n > 0)
            .ok_or("invalid spatial grid dimensions")?;
        // Compare direct gains before narrowing or quantization can hide a difference.
        let identical_planes = doc.lens_shading_map[1..]
            .iter()
            .all(|plane| plane == &doc.lens_shading_map[0]);
        let mut planes = Vec::with_capacity(4);
        for plane in doc.lens_shading_map {
            if plane.len() != count as usize {
                return Err("map plane length differs from grid dimensions".into());
            }
            let mut converted = Vec::with_capacity(plane.len());
            for gain in plane {
                if !gain.is_finite() || gain < 1.0 {
                    return Err("direct spatial gains must be finite and at least one".into());
                }
                let t =
                    (1.0 + (gain - 1.0) / f64::from(MOTIONCAM_PIXEL_GAIN_LINEAR_STRENGTH)) as f32;
                if f64::from(t) * VIGNETTE_GAIN_SCALE as f64 >= i64::MAX as f64 {
                    return Err("spatial gain exceeds fixed-point range".into());
                }
                converted.push(t);
            }
            planes.push(converted);
        }
        let map = LensShadingMap::new(w, h, planes).map_err(|e| e.to_string())?;
        let quantized = PreparedFixedLensShadingMap::from_typed_map(&map)
            .map_err(|e| e.to_string())?
            .into_quantized_planes();
        let max_q = *quantized
            .iter()
            .flatten()
            .max()
            .ok_or("empty spatial grid")?;
        Ok(Self(Arc::new(ProfileData {
            path: path.into(),
            json,
            source,
            original,
            pattern,
            identical_planes,
            map,
            quantized,
            max_q,
        })))
    }

    /// Exact admitted bytes for producers that run in a child process.
    pub fn json_bytes(&self) -> &[u8] {
        &self.0.json
    }

    pub fn path(&self) -> &Path {
        &self.0.path
    }

    pub fn prepared(&self) -> PreparedFixedLensShadingMap<'_> {
        PreparedFixedLensShadingMap::borrow_quantized(&self.0.map, &self.0.quantized)
    }

    /// The profile lacks a crop origin. A selected cropped map describes the same
    /// mode. Crossing raster sizes requires a full-array profile and proven registration.
    pub fn validate_geometry(
        &self,
        frame: &FrameMetadata,
        pattern: BayerPattern,
        geometry: ResolvedFrameGeometry,
    ) -> Result<(), VignetteCorrectionError> {
        let data = &self.0;
        let same_original = (frame.original_width, frame.original_height)
            == (Some(data.original.width), Some(data.original.height));
        let same_mode = geometry.declared == geometry.effective
            && data.source == geometry.effective
            && same_original;
        let full_map = geometry
            .sensor_registration
            .filter(|r| data.source == r.full && data.original == r.full);
        let cfa_matches = if let Some(r) = full_map.filter(|_| !same_mode) {
            if r.spacing == [1, 1] {
                crate::math::bayer_site_label(
                    data.pattern,
                    r.origin[0] as usize,
                    r.origin[1] as usize,
                ) == crate::math::bayer_site_label(pattern, 0, 0)
            } else {
                data.pattern == pattern
            }
        } else {
            data.pattern == pattern
        };
        if !data.identical_planes && !cfa_matches {
            return Err(VignetteCorrectionError::InvalidCustomProfile(
                "CFA does not match this recording".into(),
            ));
        }
        if !same_mode && full_map.is_none() {
            return Err(VignetteCorrectionError::InvalidCustomProfile(format!(
                "{}×{} profile (original {}×{}) is incompatible with {}×{} recording geometry",
                data.source.width,
                data.source.height,
                data.original.width,
                data.original.height,
                geometry.effective.width,
                geometry.effective.height
            )));
        }
        Ok(())
    }

    pub fn validate_coefficients(
        &self,
        facts: &FixedPointVignetteInputFacts<'_>,
    ) -> Result<(), VignetteCorrectionError> {
        let max_k = motioncam_compatible_gain_q16_from_raw_gain_q(self.0.max_q, facts, 0, 0)?;
        // CPU fixed correction adds half a Q32 unit before its final divide.
        // Prove that every representable raw u16 remains safe, including headroom.
        let max_signal = (i64::from(u16::MAX) * VIGNETTE_GAIN_SCALE
            - facts.input_black_level_q.iter().min().copied().unwrap_or(0))
        .max(0);
        let rounded_product = max_signal
            .checked_mul(max_k)
            .and_then(|v| v.checked_add(VIGNETTE_GAIN_SCALE * VIGNETTE_GAIN_SCALE / 2));
        if u32::try_from(max_k).is_err() || rounded_product.is_none() {
            return Err(VignetteCorrectionError::InvalidCustomProfile(
                "spatial gain exceeds the coefficient range at this frame's levels".into(),
            ));
        }
        crate::GpuVignetteCorrectionParams::from_fixed_facts(facts)?;
        Ok(())
    }
}
