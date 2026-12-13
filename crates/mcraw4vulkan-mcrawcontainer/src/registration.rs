//! Registration of a physically stored mosaic in a known full active array.
//! A capture offset describes already removed samples. It is never a byte offset.
use crate::McrawContainerError;
use mcraw4vulkan_core::{FrameDimensions, SensorRegistration};
use serde_json::Value;

#[derive(Debug, Clone, Copy)]
pub struct SensorReference {
    full: FrameDimensions,
    intrinsics: [f64; 5],
}

#[derive(Debug, Clone, Copy)]
pub struct CaptureWindow {
    original: FrameDimensions,
    origin: [f64; 2],
    spacing: [f64; 2],
    binned: bool,
    scaler_crop: [u32; 4],
    intrinsics: [f64; 5],
}

fn integer(value: f64) -> Option<u32> {
    (value >= 0. && value <= f64::from(u32::MAX) && value.fract() == 0.).then_some(value as u32)
}

fn number(value: &Value) -> Option<u32> {
    integer(value.as_f64()?)
}

fn rect(value: &Value) -> Option<[u32; 4]> {
    let [x, y, w, h] = value.as_array()?.as_slice() else {
        return None;
    };
    Some([number(x)?, number(y)?, number(w)?, number(h)?])
}

fn intrinsics(value: &Value) -> Option<[f64; 5]> {
    let [fx, fy, cx, cy, skew] = value["lensIntrinsicCalibration"].as_array()?.as_slice() else {
        return None;
    };
    let k = [
        fx.as_f64()?,
        fy.as_f64()?,
        cx.as_f64()?,
        cy.as_f64()?,
        skew.as_f64()?,
    ];
    (k[0] > 0. && k[1] > 0.).then_some(k)
}

impl SensorReference {
    pub(crate) fn read(camera: &Value) -> Option<Self> {
        let [w, h] = camera["pixelArraySize"].as_array()?.as_slice() else {
            return None;
        };
        let full = FrameDimensions {
            width: number(w)?,
            height: number(h)?,
        };
        let bounds = [0, 0, full.width, full.height];
        if rect(&camera["preCorrectionActiveArrayRect"])? != bounds
            || rect(&camera["activeArrayRect"])? != bounds
        {
            return None;
        }
        Some(Self {
            full,
            intrinsics: intrinsics(camera)?,
        })
    }
}

impl CaptureWindow {
    pub(crate) fn read(frame: &Value) -> Option<Self> {
        if frame["compressionType"].as_u64() != Some(7)
            || frame["needRemosaic"].as_bool() != Some(false)
            || frame["sensorPixelMode"].as_u64() != Some(0)
            || frame["zoomRatio"].as_f64() != Some(1.)
        {
            return None;
        }
        let spacing = [
            frame["pixelWidth"].as_f64()?,
            frame["pixelHeight"].as_f64()?,
        ];
        Some(Self {
            original: FrameDimensions {
                width: number(&frame["originalWidth"])?,
                height: number(&frame["originalHeight"])?,
            },
            origin: [frame["originX"].as_f64()?, frame["originY"].as_f64()?],
            binned: frame["isBinned"].as_bool()?,
            spacing,
            scaler_crop: rect(&frame["scalerCropRegion"])?,
            intrinsics: intrinsics(frame)?,
        })
    }

    pub(crate) fn register(
        self,
        reference: SensorReference,
        stored: FrameDimensions,
    ) -> Result<Option<SensorRegistration>, McrawContainerError> {
        let full = reference.full;
        if self.scaler_crop != [0, 0, full.width, full.height]
            || [0, 1, 4]
                .into_iter()
                .any(|i| self.intrinsics[i] != reference.intrinsics[i])
        {
            return Ok(None);
        }
        let invalid = || {
            McrawContainerError::InvalidMetadata(
                "crop rectangle is empty or exceeds the recorded original image".into(),
            )
        };
        // A different optical basis or an uncorroborated translation cannot
        // locate a full-array calibration. The stored pixels remain decodable.
        let mut leading = [0; 2];
        for (i, (original, sensor)) in [
            (self.original.width, full.width),
            (self.original.height, full.height),
        ]
        .into_iter()
        .enumerate()
        {
            let delta = reference.intrinsics[i + 2] - self.intrinsics[i + 2];
            let Some(trim) = integer(delta.round()) else {
                return Ok(None);
            };
            if (delta - f64::from(trim)).abs() > 0.001
                || trim.checked_add(original).is_none_or(|n| n > sensor)
            {
                return Ok(None);
            }
            leading[i] = trim;
        }

        if self.origin.iter().any(|p| *p < 0.) || self.spacing.iter().any(|p| *p <= 0.) {
            return Err(invalid());
        }
        let [Some(dx), Some(dy)] = self.spacing.map(integer) else {
            return Ok(None);
        };
        let [Some(x), Some(y)] = self.origin.map(integer) else {
            return Ok(None);
        };
        let spacing = [dx, dy];
        if !matches!((self.binned, spacing), (false, [1, 1]) | (true, [2, 2])) {
            // Sample aspect and other resampling modes do not prove this mapping.
            return Ok(None);
        }

        let local = [x, y];
        let mut origin = [0; 2];
        for (i, (size, limit)) in [
            (stored.width, self.original.width),
            (stored.height, self.original.height),
        ]
        .into_iter()
        .enumerate()
        {
            let end = size
                .checked_mul(spacing[i])
                .and_then(|n| local[i].checked_add(n));
            if size == 0 || end.is_none_or(|v| v > limit) {
                return Err(invalid());
            }
            origin[i] = leading[i] + local[i]; // bounded by trim + original above
        }
        Ok(Some(SensorRegistration {
            full,
            original: self.original,
            origin,
            spacing,
            stored,
        }))
    }
}
