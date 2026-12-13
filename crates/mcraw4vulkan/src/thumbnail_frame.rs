//! A display-ready thumbnail from one indexed RAW frame, entirely on the CPU.
use std::path::Path;

use anyhow::{Result, ensure};
use mcraw4vulkan_core::{BayerPattern, FrameDimensions};
use mcraw4vulkan_cpu::raw_decoder::decode_frame_payload_to_decoded_bayer_u16_frame;
use mcraw4vulkan_mcrawcontainer::MidpointFrame;
use mcraw4vulkan_render::{BayerColor, GpuRenderColorParams, cfa_color_at, srgb_oetf};
use serde_json::Value;

use crate::display_window::{DisplayCliVignette, DisplayFrameFacts};

pub(crate) const WIDTH: u32 = 320;
pub(crate) const HEIGHT: u32 = 180;

pub(crate) fn render_midpoint(path: &Path) -> Result<Vec<u8>> {
    let frame = MidpointFrame::read(path)?;
    let facts = DisplayFrameFacts::from_metadata(
        frame.frame_number,
        &frame.camera,
        &frame.camera_json,
        &frame.metadata,
        frame.geometry,
        DisplayCliVignette::NoCorrection,
        None,
    )?;
    let frame_json = serde_json::from_str(&frame.metadata_json)?;
    let camera_json: Value = serde_json::from_str(&frame.camera_json)?;
    let fit = ThumbnailFit::from_metadata(facts.dimensions, &frame_json, &camera_json)?;

    let (raw, _) = decode_frame_payload_to_decoded_bayer_u16_frame(
        &frame.payload,
        frame.geometry.extraction(),
        facts.payload_layout,
    )?;
    let raw = raw.with_resolved_geometry(frame.geometry)?;
    let bayer = BayerImage {
        bytes: raw.pixel_bytes_le(),
        dimensions: facts.dimensions,
        pattern: facts.bayer_pattern,
        black: facts.black_level,
        white: facts.white_level,
    };

    let mut canvas = vec![0; (WIDTH * HEIGHT * 3) as usize];
    for y in 0..fit.height {
        let sy = sample_center(y, fit.height, facts.dimensions.height);
        for x in 0..fit.width {
            let sx = sample_center(x, fit.width, facts.dimensions.width);
            let rgb = sdr_pixel(bayer.bilinear(sx, sy), &facts.sdr_color);
            let (dx, dy) = fit.destination(x, y);
            let start = ((dy * WIDTH + dx) * 3) as usize;
            canvas[start..start + 3].copy_from_slice(&rgb);
        }
    }
    Ok(canvas)
}

fn sample_center(pixel: u32, output_size: u32, source_size: u32) -> u32 {
    (u64::from(2 * pixel + 1) * u64::from(source_size) / u64::from(2 * output_size)) as u32
}

// MotionCam per-frame screen orientation, independent of the camera mounting angle.
struct ThumbnailFit {
    width: u32,
    height: u32,
    orientation: u8,
    flipped: bool,
    displayed_width: u32,
    left: u32,
    top: u32,
}

impl ThumbnailFit {
    fn from_metadata(size: FrameDimensions, frame: &Value, camera: &Value) -> Result<Self> {
        let orientation = frame["orientation"].as_i64().unwrap_or(2);
        ensure!(
            (0..=3).contains(&orientation),
            "unsupported thumbnail orientation"
        );
        let flipped = camera["extraData"]["postProcessSettings"]["flipped"]
            .as_bool()
            .unwrap_or(false);
        let pixel_width = frame["pixelWidth"].as_f64().unwrap_or(1.);
        let pixel_height = frame["pixelHeight"].as_f64().unwrap_or(1.);
        let aspect = f64::from(size.width) * pixel_width / (f64::from(size.height) * pixel_height);
        ensure!(
            pixel_width > 0. && pixel_height > 0. && aspect.is_finite() && aspect > 0.,
            "invalid thumbnail pixel aspect ratio"
        );

        let portrait = orientation < 2;
        let (max_width, max_height) = if portrait {
            (HEIGHT, WIDTH)
        } else {
            (WIDTH, HEIGHT)
        };
        let (width, height) = if aspect > f64::from(max_width) / f64::from(max_height) {
            (
                max_width,
                (f64::from(max_width) / aspect).round().max(1.) as u32,
            )
        } else {
            (
                (f64::from(max_height) * aspect).round().max(1.) as u32,
                max_height,
            )
        };
        let (displayed_width, displayed_height) = if portrait {
            (height, width)
        } else {
            (width, height)
        };
        Ok(Self {
            width,
            height,
            orientation: orientation as u8,
            flipped,
            displayed_width,
            left: (WIDTH - displayed_width) / 2,
            top: (HEIGHT - displayed_height) / 2,
        })
    }

    fn destination(&self, x: u32, y: u32) -> (u32, u32) {
        let (dx, dy) = match self.orientation {
            0 => (self.height - 1 - y, x),
            1 => (y, self.width - 1 - x),
            3 => (self.width - 1 - x, self.height - 1 - y),
            _ => (x, y),
        };
        let dx = if self.flipped {
            self.displayed_width - 1 - dx
        } else {
            dx
        };
        (self.left + dx, self.top + dy)
    }
}

struct BayerImage<'a> {
    bytes: &'a [u8],
    dimensions: FrameDimensions,
    pattern: BayerPattern,
    black: [f32; 4],
    white: f32,
}

impl BayerImage<'_> {
    fn sample(&self, x: u32, y: u32) -> f32 {
        let offset = 2 * (y as usize * self.dimensions.width as usize + x as usize);
        let raw = f32::from(u16::from_le_bytes([
            self.bytes[offset],
            self.bytes[offset + 1],
        ]));
        let black = self.black[((y % 2) * 2 + x % 2) as usize];
        ((raw - black) / (self.white - black).max(1.)).clamp(0., 1.)
    }

    /// Evaluate the preview's bilinear Bayer reconstruction only at fitted pixel centers.
    fn bilinear(&self, x: u32, y: u32) -> [f32; 3] {
        let left = x.saturating_sub(1);
        let right = (x + 1).min(self.dimensions.width - 1);
        let up = y.saturating_sub(1);
        let down = (y + 1).min(self.dimensions.height - 1);
        let center = self.sample(x, y);
        let horizontal = 0.5 * (self.sample(left, y) + self.sample(right, y));
        let vertical = 0.5 * (self.sample(x, up) + self.sample(x, down));
        let diagonal = || {
            0.25 * (self.sample(left, up)
                + self.sample(right, up)
                + self.sample(left, down)
                + self.sample(right, down))
        };
        match cfa_color_at(self.pattern, x, y) {
            BayerColor::Red => [center, 0.5 * (horizontal + vertical), diagonal()],
            BayerColor::Blue => [diagonal(), 0.5 * (horizontal + vertical), center],
            BayerColor::Green if cfa_color_at(self.pattern, x ^ 1, y) == BayerColor::Red => {
                [horizontal, center, vertical]
            }
            BayerColor::Green => [vertical, center, horizontal],
        }
    }
}

fn sdr_pixel(raw: [f32; 3], color: &GpuRenderColorParams) -> [u8; 3] {
    // Limit white-balanced camera values before the matrix so saturated daylight
    // highlights stay neutral in the 8-bit playlist preview.
    let [r, g, b] = std::array::from_fn(|i| (raw[i] * color.white_balance_rgb[i]).min(1.));
    std::array::from_fn(|i| {
        let m = &color.camera_to_srgb[i * 3..i * 3 + 3];
        (255. * srgb_oetf(r * m[0] + g * m[1] + b * m[2])).round() as u8
    })
}
