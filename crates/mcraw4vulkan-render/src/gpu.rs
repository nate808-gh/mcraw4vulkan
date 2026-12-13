use std::time::Instant;

use mcraw4vulkan_core::{BayerPattern, FrameDimensions};

use crate::DisplayRenderError;
use crate::shader::DISPLAY_RGB_WGSL;
use crate::stats::PreviewRenderStats;

// WGSL Params contains two four-word headers and five aligned rows of floats.
const RENDER_PARAMS_BYTE_LEN_USIZE: usize = 112;
const RENDER_PARAMS_BYTE_LEN: u64 = RENDER_PARAMS_BYTE_LEN_USIZE as u64;
const IDENTITY_3X3: [f64; 9] = [
    1.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, //
    0.0, 0.0, 1.0,
];
const XYZ_D65_TO_LINEAR_SRGB: [f64; 9] = [
    3.2404542, -1.5371385, -0.4985314, //
    -0.9692660, 1.8760108, 0.0415560, //
    0.0556434, -0.2040259, 1.0572252,
];
const BRADFORD_D50_TO_D65: [f64; 9] = [
    0.9555766, -0.0230393, 0.0631636, //
    -0.0282895, 1.0099416, 0.0210077, //
    0.0122982, -0.0204830, 1.3299098,
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PreviewTextureFormat {
    #[default]
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8Unorm,
    Bgra8UnormSrgb,
}

impl PreviewTextureFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Rgba8Unorm => "rgba8unorm",
            Self::Rgba8UnormSrgb => "rgba8unorm-srgb",
            Self::Bgra8Unorm => "bgra8unorm",
            Self::Bgra8UnormSrgb => "bgra8unorm-srgb",
        }
    }

    pub fn parse_label(value: &str) -> Option<Self> {
        match value {
            "rgba8unorm" | "rgba8" => Some(Self::Rgba8Unorm),
            "rgba8unorm-srgb" | "rgba8-srgb" => Some(Self::Rgba8UnormSrgb),
            "bgra8unorm" | "bgra8" => Some(Self::Bgra8Unorm),
            "bgra8unorm-srgb" | "bgra8-srgb" => Some(Self::Bgra8UnormSrgb),
            _ => None,
        }
    }

    pub fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
            Self::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            Self::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
            Self::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
        }
    }

    pub fn bytes_per_pixel(self) -> u64 {
        4
    }

    fn supports_compute_storage_write(self) -> bool {
        // This compute path writes only rgba8unorm storage textures. sRGB formats are
        // not storage targets, and BGRA writes require optional format support.
        matches!(self, Self::Rgba8Unorm)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PreviewTransferMode {
    #[default]
    ShaderSrgb,
    HardwareSrgb,
}

impl PreviewTransferMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::ShaderSrgb => "shader-srgb",
            Self::HardwareSrgb => "hardware-srgb",
        }
    }

    pub fn parse_label(value: &str) -> Option<Self> {
        match value {
            "shader-srgb" | "shader_srgb" => Some(Self::ShaderSrgb),
            "hardware-srgb" | "hardware_srgb" => Some(Self::HardwareSrgb),
            _ => None,
        }
    }

    pub fn applies_shader_srgb(self) -> bool {
        matches!(self, Self::ShaderSrgb)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PreviewScaleMode {
    #[default]
    FullResolution,
    Half,
    Quarter,
    Explicit {
        width: u32,
        height: u32,
    },
}

impl PreviewScaleMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::FullResolution => "full",
            Self::Half => "half",
            Self::Quarter => "quarter",
            Self::Explicit { .. } => "explicit",
        }
    }

    pub fn resolve(self, input: FrameDimensions) -> Result<FrameDimensions, DisplayRenderError> {
        let dimensions = match self {
            Self::FullResolution => input,
            Self::Half => FrameDimensions {
                width: (input.width / 2).max(1),
                height: (input.height / 2).max(1),
            },
            Self::Quarter => FrameDimensions {
                width: (input.width / 4).max(1),
                height: (input.height / 4).max(1),
            },
            Self::Explicit { width, height } => FrameDimensions { width, height },
        };
        if dimensions.width == 0 || dimensions.height == 0 {
            return Err(DisplayRenderError::InvalidDimensions { dimensions });
        }
        Ok(dimensions)
    }
}

/// Black-subtracted, spatially corrected codes use a different white from source RAW
/// and retain headroom above that white until after reconstruction and white balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderSampleDomain {
    white_level: f32,
    sample_limit: f32,
    corrected: bool,
}

impl RenderSampleDomain {
    pub const fn raw(white_level: f32) -> Self {
        Self {
            white_level,
            sample_limit: white_level,
            corrected: false,
        }
    }

    pub const fn corrected(corrected_white: f32, sample_limit: f32) -> Self {
        Self {
            white_level: corrected_white,
            sample_limit,
            corrected: true,
        }
    }

    fn validate(self) -> Result<(), DisplayRenderError> {
        if !self.white_level.is_finite() || self.white_level <= 0.0 {
            return Err(DisplayRenderError::InvalidParams(
                "preview white level must be finite and positive".to_string(),
            ));
        }
        if !self.sample_limit.is_finite() || self.sample_limit < self.white_level {
            return Err(DisplayRenderError::InvalidParams(
                "preview sample limit must be finite and at least the white level".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GpuRenderColorMode {
    #[default]
    MetadataSrgb,
}

impl GpuRenderColorMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::MetadataSrgb => "metadata-srgb",
        }
    }

    pub fn parse_label(value: &str) -> Option<Self> {
        match value {
            "metadata-srgb" => Some(Self::MetadataSrgb),
            _ => None,
        }
    }

    fn shader_value(self) -> u32 {
        match self {
            Self::MetadataSrgb => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuRenderCalibrationIlluminant {
    StandardA,
    D65,
    Other,
}

impl GpuRenderCalibrationIlluminant {
    pub fn label(self) -> &'static str {
        match self {
            Self::StandardA => "standard-a",
            Self::D65 => "d65",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuRenderColorMatrixSource {
    ForwardMatrix1,
    ForwardMatrix2,
    InverseColorMatrix1,
    InverseColorMatrix2,
    ColorMatrixAdapted,
    IdentityFallback,
}

impl GpuRenderColorMatrixSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::ForwardMatrix1 => "forward-matrix-1",
            Self::ForwardMatrix2 => "forward-matrix-2",
            Self::InverseColorMatrix1 => "inverse-color-matrix-1",
            Self::InverseColorMatrix2 => "inverse-color-matrix-2",
            Self::IdentityFallback => "identity-fallback",
            Self::ColorMatrixAdapted => "colormatrix-adapted-d50",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuRenderColorMetadata {
    pub color_matrix1: Option<[f64; 9]>,
    pub color_matrix2: Option<[f64; 9]>,
    pub forward_matrix1: Option<[f64; 9]>,
    pub forward_matrix2: Option<[f64; 9]>,
    pub illuminant1: Option<GpuRenderCalibrationIlluminant>,
    pub illuminant2: Option<GpuRenderCalibrationIlluminant>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuRenderColorParams {
    pub mode: GpuRenderColorMode,
    pub white_balance_rgb: [f32; 3],
    pub camera_to_srgb: [f32; 9],
    pub apply_srgb_transfer: bool,
    pub matrix_source: GpuRenderColorMatrixSource,
    pub selected_illuminant: Option<GpuRenderCalibrationIlluminant>,
    pub camera_to_xyz_d50: [f64; 9],
}

impl GpuRenderColorParams {
    /// Validated DNG ColorMatrix-only transform, including white adaptation.
    /// The shader receives unbalanced camera RGB, so no second neutral division.
    pub fn from_camera_to_xyz_d50(camera_to_xyz_d50: [f64; 9]) -> Result<Self, DisplayRenderError> {
        let matrix = multiply_3x3(
            XYZ_D65_TO_LINEAR_SRGB,
            multiply_3x3(BRADFORD_D50_TO_D65, camera_to_xyz_d50),
        );
        if matrix
            .iter()
            .any(|v| !v.is_finite() || !(*v as f32).is_finite())
        {
            return Err(DisplayRenderError::InvalidParams(
                "camera to sRGB matrix must be finite".to_owned(),
            ));
        }
        Ok(Self {
            mode: GpuRenderColorMode::MetadataSrgb,
            white_balance_rgb: [1.0; 3],
            camera_to_srgb: f64_matrix_to_f32(matrix),
            apply_srgb_transfer: true,
            matrix_source: GpuRenderColorMatrixSource::ColorMatrixAdapted,
            selected_illuminant: None,
            camera_to_xyz_d50,
        })
    }

    pub fn from_metadata(
        mode: GpuRenderColorMode,
        as_shot_neutral: Option<[f64; 3]>,
        metadata: GpuRenderColorMetadata,
    ) -> Result<Self, DisplayRenderError> {
        let selection = select_camera_to_xyz_d50(metadata)?;
        // DNG ForwardMatrix is camera RGB -> XYZ D50 after white balance. DNG
        // ColorMatrix has the opposite direction, so the fallback inverts it
        // before this display chain:
        // XYZ_D65_to_sRGB * Bradford(D50->D65) * camera_to_XYZ_D50.
        let camera_to_xyz_for_srgb = multiply_3x3(BRADFORD_D50_TO_D65, selection.camera_to_xyz_d50);
        let camera_to_srgb = multiply_3x3(XYZ_D65_TO_LINEAR_SRGB, camera_to_xyz_for_srgb);

        if !camera_to_srgb.iter().all(|value| value.is_finite()) {
            return Err(DisplayRenderError::InvalidParams(
                "camera to sRGB matrix must be finite".to_string(),
            ));
        }

        Ok(Self {
            mode,
            white_balance_rgb: white_balance_from_as_shot_neutral(as_shot_neutral),
            camera_to_srgb: f64_matrix_to_f32(camera_to_srgb),
            apply_srgb_transfer: true,
            matrix_source: selection.source,
            selected_illuminant: selection.illuminant,
            camera_to_xyz_d50: selection.camera_to_xyz_d50,
        })
    }
}

impl Default for GpuRenderColorParams {
    fn default() -> Self {
        Self::from_metadata(
            GpuRenderColorMode::MetadataSrgb,
            None,
            GpuRenderColorMetadata::default(),
        )
        .expect("identity fallback color params build")
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CameraToXyzSelection {
    camera_to_xyz_d50: [f64; 9],
    source: GpuRenderColorMatrixSource,
    illuminant: Option<GpuRenderCalibrationIlluminant>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviewRenderConfig {
    pub dimensions: FrameDimensions,
    pub bayer_pattern: BayerPattern,
    pub black_level: [f32; 4],
    pub sample_domain: RenderSampleDomain,
    pub color: GpuRenderColorParams,
    pub texture_format: PreviewTextureFormat,
    pub transfer_mode: PreviewTransferMode,
    pub scale_mode: PreviewScaleMode,
}

impl PreviewRenderConfig {
    pub fn output_dimensions(self) -> Result<FrameDimensions, DisplayRenderError> {
        self.scale_mode.resolve(self.dimensions)
    }

    fn validate(self) -> Result<PreviewRenderOutputInfo, DisplayRenderError> {
        if self.dimensions.width == 0 || self.dimensions.height == 0 {
            return Err(DisplayRenderError::InvalidDimensions {
                dimensions: self.dimensions,
            });
        }
        if !self.texture_format.supports_compute_storage_write() {
            return Err(DisplayRenderError::InvalidParams(format!(
                "{} preview textures are parsed for future display/surface selection, but GPU-DISPLAY-B compute output currently implements rgba8unorm storage textures only",
                self.texture_format.label()
            )));
        }
        self.sample_domain.validate()?;
        for (index, value) in self.black_level.into_iter().enumerate() {
            if !value.is_finite() || value < 0.0 {
                return Err(DisplayRenderError::InvalidParams(format!(
                    "black level {index} must be finite and non-negative"
                )));
            }
        }
        for (index, value) in self.color.white_balance_rgb.into_iter().enumerate() {
            if !value.is_finite() || value < 0.0 {
                return Err(DisplayRenderError::InvalidParams(format!(
                    "white balance component {index} must be finite and non-negative"
                )));
            }
        }
        for (index, value) in self.color.camera_to_srgb.into_iter().enumerate() {
            if !value.is_finite() {
                return Err(DisplayRenderError::InvalidParams(format!(
                    "camera to sRGB matrix component {index} must be finite"
                )));
            }
        }
        let input_pixel_count =
            self.dimensions
                .pixel_count()
                .ok_or(DisplayRenderError::OutputByteCountOverflow {
                    dimensions: self.dimensions,
                })?;
        u32::try_from(input_pixel_count).map_err(|_| {
            DisplayRenderError::OutputByteCountOverflow {
                dimensions: self.dimensions,
            }
        })?;
        let output_dimensions = self.output_dimensions()?;
        let output_pixel_count =
            output_dimensions
                .pixel_count()
                .ok_or(DisplayRenderError::OutputByteCountOverflow {
                    dimensions: output_dimensions,
                })?;
        let texture_bytes = u64::try_from(output_pixel_count)
            .map_err(|_| DisplayRenderError::OutputByteCountOverflow {
                dimensions: output_dimensions,
            })?
            .checked_mul(self.texture_format.bytes_per_pixel())
            .ok_or(DisplayRenderError::OutputByteCountOverflow {
                dimensions: output_dimensions,
            })?;
        Ok(PreviewRenderOutputInfo {
            input_dimensions: self.dimensions,
            output_dimensions,
            texture_format: self.texture_format,
            transfer_mode: self.transfer_mode,
            input_pixel_count,
            output_pixel_count,
            texture_bytes,
            no_full_frame_readback: true,
        })
    }

    fn shader_applies_srgb_transfer(self) -> bool {
        self.color.apply_srgb_transfer && self.transfer_mode.applies_shader_srgb()
    }

    fn to_uniform_bytes(self, info: PreviewRenderOutputInfo) -> [u8; RENDER_PARAMS_BYTE_LEN_USIZE] {
        let mut bytes = [0u8; RENDER_PARAMS_BYTE_LEN_USIZE];
        let words = [
            self.dimensions.width,
            self.dimensions.height,
            info.output_dimensions.width,
            info.output_dimensions.height,
            bayer_pattern_to_shader_value(self.bayer_pattern),
            self.color.mode.shader_value(),
            u32::from(self.shader_applies_srgb_transfer()),
            u32::from(self.sample_domain.corrected),
        ];
        for (index, word) in words.into_iter().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let matrix = self.color.camera_to_srgb;
        let wb = self.color.white_balance_rgb;
        let floats = [
            self.black_level[0],
            self.black_level[1],
            self.black_level[2],
            self.black_level[3],
            wb[0],
            wb[1],
            wb[2],
            self.sample_domain.white_level,
            matrix[0],
            matrix[1],
            matrix[2],
            self.sample_domain.sample_limit,
            matrix[3],
            matrix[4],
            matrix[5],
            0.0,
            matrix[6],
            matrix[7],
            matrix[8],
            0.0,
        ];
        for (index, value) in floats.into_iter().enumerate() {
            let start = 32 + index * 4;
            bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewRenderOutputInfo {
    pub input_dimensions: FrameDimensions,
    pub output_dimensions: FrameDimensions,
    pub texture_format: PreviewTextureFormat,
    pub transfer_mode: PreviewTransferMode,
    pub input_pixel_count: usize,
    pub output_pixel_count: usize,
    pub texture_bytes: u64,
    pub no_full_frame_readback: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPreviewRenderEncodeOutput {
    pub info: PreviewRenderOutputInfo,
    pub stats: PreviewRenderStats,
}

pub struct GpuPreviewTextureRenderer {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    output_texture: Option<GpuSizedTexture>,
    params_buffer: Option<GpuSizedBuffer>,
}

impl GpuPreviewTextureRenderer {
    pub fn new(device: &wgpu::Device) -> Result<Self, DisplayRenderError> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mcraw4vulkan Bayer preview texture shader"),
            source: wgpu::ShaderSource::Wgsl(DISPLAY_RGB_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mcraw4vulkan Bayer preview texture pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("preview_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bind_group_layout = pipeline.get_bind_group_layout(0);

        Ok(Self {
            pipeline,
            bind_group_layout,
            output_texture: None,
            params_buffer: None,
        })
    }

    pub fn encode_render_to_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input_buffer: &wgpu::Buffer,
        input_buffer_bytes: u64,
        config: PreviewRenderConfig,
    ) -> Result<GpuPreviewRenderEncodeOutput, DisplayRenderError> {
        let info = config.validate()?;
        let required_input_bytes = packed_u16_input_byte_len(info.input_pixel_count)?;
        if input_buffer_bytes < required_input_bytes {
            return Err(DisplayRenderError::GpuBufferSizeMismatch {
                buffer: "packed Bayer u16 preview input",
                required_bytes: required_input_bytes,
                actual_bytes: input_buffer_bytes,
            });
        }

        let texture_create_start = Instant::now();
        ensure_sized_texture(
            device,
            &mut self.output_texture,
            "mcraw4vulkan rendered preview texture",
            info.output_dimensions,
            info.texture_format,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let texture_create = texture_create_start.elapsed();

        let params_upload_start = Instant::now();
        ensure_sized_buffer(
            device,
            &mut self.params_buffer,
            "mcraw4vulkan preview render params",
            RENDER_PARAMS_BYTE_LEN,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let params_buffer = &self
            .params_buffer
            .as_ref()
            .expect("preview params buffer was just ensured")
            .buffer;
        let uniform_bytes = config.to_uniform_bytes(info);
        queue.write_buffer(params_buffer, 0, &uniform_bytes);
        let params_upload = params_upload_start.elapsed();

        let output_view = &self
            .output_texture
            .as_ref()
            .expect("preview texture was just ensured")
            .view;

        let bind_group_start = Instant::now();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mcraw4vulkan Bayer preview texture bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer_binding(input_buffer, 0, required_input_bytes)?,
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: buffer_binding(params_buffer, 0, RENDER_PARAMS_BYTE_LEN)?,
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(output_view),
                },
            ],
        });
        let bind_group_elapsed = bind_group_start.elapsed();

        let dispatch_encode_start = Instant::now();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mcraw4vulkan Bayer preview texture compute pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                info.output_dimensions.width.div_ceil(16),
                info.output_dimensions.height.div_ceil(16),
                1,
            );
        }
        let dispatch_encode = dispatch_encode_start.elapsed();

        Ok(GpuPreviewRenderEncodeOutput {
            info,
            stats: PreviewRenderStats {
                input_bytes: required_input_bytes,
                texture_bytes: info.texture_bytes,
                tile_count: 1,
                max_tile_pixels: u64::try_from(info.output_pixel_count).unwrap_or(u64::MAX),
                texture_create,
                params_upload,
                bind_group: bind_group_elapsed,
                dispatch_encode,
            },
        })
    }

    pub fn texture(&self) -> Result<&wgpu::Texture, DisplayRenderError> {
        self.output_texture
            .as_ref()
            .map(|texture| &texture.texture)
            .ok_or_else(|| DisplayRenderError::Gpu("preview texture is not allocated".to_string()))
    }

    pub fn texture_view(&self) -> Result<&wgpu::TextureView, DisplayRenderError> {
        self.output_texture
            .as_ref()
            .map(|texture| &texture.view)
            .ok_or_else(|| {
                DisplayRenderError::Gpu("preview texture view is not allocated".to_string())
            })
    }
}

struct GpuSizedTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    dimensions: FrameDimensions,
    format: PreviewTextureFormat,
}

struct GpuSizedBuffer {
    buffer: wgpu::Buffer,
    size: u64,
}

fn ensure_sized_buffer(
    device: &wgpu::Device,
    slot: &mut Option<GpuSizedBuffer>,
    label: &'static str,
    required_size: u64,
    usage: wgpu::BufferUsages,
) {
    let needs_allocation = slot
        .as_ref()
        .map(|existing| existing.size < required_size)
        .unwrap_or(true);

    if needs_allocation {
        *slot = Some(GpuSizedBuffer {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: required_size.max(1),
                usage,
                mapped_at_creation: false,
            }),
            size: required_size.max(1),
        });
    }
}

fn ensure_sized_texture(
    device: &wgpu::Device,
    slot: &mut Option<GpuSizedTexture>,
    label: &'static str,
    dimensions: FrameDimensions,
    format: PreviewTextureFormat,
    usage: wgpu::TextureUsages,
) {
    let needs_allocation = slot
        .as_ref()
        .map(|existing| existing.dimensions != dimensions || existing.format != format)
        .unwrap_or(true);

    if needs_allocation {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: dimensions.width,
                height: dimensions.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: format.wgpu_format(),
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        *slot = Some(GpuSizedTexture {
            texture,
            view,
            dimensions,
            format,
        });
    }
}

fn packed_u16_input_byte_len(pixel_count: usize) -> Result<u64, DisplayRenderError> {
    let word_count = pixel_count.div_ceil(2);
    let bytes = word_count.checked_mul(std::mem::size_of::<u32>()).ok_or(
        DisplayRenderError::OutputByteCountOverflow {
            dimensions: FrameDimensions {
                width: u32::MAX,
                height: u32::MAX,
            },
        },
    )?;
    u64::try_from(bytes).map_err(|_| DisplayRenderError::OutputByteCountOverflow {
        dimensions: FrameDimensions {
            width: u32::MAX,
            height: u32::MAX,
        },
    })
}

fn buffer_binding<'a>(
    buffer: &'a wgpu::Buffer,
    offset: u64,
    size: u64,
) -> Result<wgpu::BindingResource<'a>, DisplayRenderError> {
    let size = wgpu::BufferSize::new(size).ok_or_else(|| {
        DisplayRenderError::Gpu("render buffer binding size must be non-zero".to_string())
    })?;
    Ok(wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset,
        size: Some(size),
    }))
}

pub fn bayer_pattern_shader_value(pattern: BayerPattern) -> u32 {
    match pattern {
        BayerPattern::Rggb => 0,
        BayerPattern::Bggr => 1,
        BayerPattern::Grbg => 2,
        BayerPattern::Gbrg => 3,
    }
}

fn bayer_pattern_to_shader_value(pattern: BayerPattern) -> u32 {
    bayer_pattern_shader_value(pattern)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayerColor {
    Red,
    Green,
    Blue,
}

pub fn cfa_color_at(pattern: BayerPattern, x: u32, y: u32) -> BayerColor {
    let position = ((y & 1) * 2) + (x & 1);
    match pattern {
        BayerPattern::Rggb => match position {
            0 => BayerColor::Red,
            3 => BayerColor::Blue,
            _ => BayerColor::Green,
        },
        BayerPattern::Bggr => match position {
            0 => BayerColor::Blue,
            3 => BayerColor::Red,
            _ => BayerColor::Green,
        },
        BayerPattern::Grbg => match position {
            1 => BayerColor::Red,
            2 => BayerColor::Blue,
            _ => BayerColor::Green,
        },
        BayerPattern::Gbrg => match position {
            1 => BayerColor::Blue,
            2 => BayerColor::Red,
            _ => BayerColor::Green,
        },
    }
}

pub fn white_balance_from_as_shot_neutral(as_shot_neutral: Option<[f64; 3]>) -> [f32; 3] {
    let Some(neutral) = as_shot_neutral else {
        return [1.0, 1.0, 1.0];
    };
    if neutral
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return [1.0, 1.0, 1.0];
    }
    [
        (neutral[1] / neutral[0]) as f32,
        1.0,
        (neutral[1] / neutral[2]) as f32,
    ]
}

pub fn srgb_oetf(linear: f32) -> f32 {
    let linear = linear.clamp(0.0, 1.0);
    if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

pub fn bradford_d50_to_d65_matrix() -> [f64; 9] {
    BRADFORD_D50_TO_D65
}

pub fn xyz_d65_to_linear_srgb_matrix() -> [f64; 9] {
    XYZ_D65_TO_LINEAR_SRGB
}

fn select_camera_to_xyz_d50(
    metadata: GpuRenderColorMetadata,
) -> Result<CameraToXyzSelection, DisplayRenderError> {
    if let Some((matrix, source, illuminant)) = select_forward_matrix(metadata) {
        return Ok(CameraToXyzSelection {
            camera_to_xyz_d50: matrix,
            source,
            illuminant,
        });
    }

    if let Some((matrix, source, illuminant)) = select_color_matrix(metadata) {
        let camera_to_xyz_d50 = invert_3x3(matrix).ok_or_else(|| {
            DisplayRenderError::InvalidParams(format!(
                "{} is singular; ColorMatrix direction is XYZ to camera and must be inverted",
                source.label()
            ))
        })?;
        return Ok(CameraToXyzSelection {
            camera_to_xyz_d50,
            source,
            illuminant,
        });
    }

    Ok(CameraToXyzSelection {
        camera_to_xyz_d50: IDENTITY_3X3,
        source: GpuRenderColorMatrixSource::IdentityFallback,
        illuminant: None,
    })
}

fn select_forward_matrix(
    metadata: GpuRenderColorMetadata,
) -> Option<(
    [f64; 9],
    GpuRenderColorMatrixSource,
    Option<GpuRenderCalibrationIlluminant>,
)> {
    select_d65_matrix(
        metadata.forward_matrix1,
        GpuRenderColorMatrixSource::ForwardMatrix1,
        metadata.illuminant1,
        metadata.forward_matrix2,
        GpuRenderColorMatrixSource::ForwardMatrix2,
        metadata.illuminant2,
    )
    .or_else(|| {
        metadata
            .forward_matrix2
            .map(|matrix| {
                (
                    matrix,
                    GpuRenderColorMatrixSource::ForwardMatrix2,
                    metadata.illuminant2,
                )
            })
            .or_else(|| {
                metadata.forward_matrix1.map(|matrix| {
                    (
                        matrix,
                        GpuRenderColorMatrixSource::ForwardMatrix1,
                        metadata.illuminant1,
                    )
                })
            })
    })
}

fn select_color_matrix(
    metadata: GpuRenderColorMetadata,
) -> Option<(
    [f64; 9],
    GpuRenderColorMatrixSource,
    Option<GpuRenderCalibrationIlluminant>,
)> {
    select_d65_matrix(
        metadata.color_matrix1,
        GpuRenderColorMatrixSource::InverseColorMatrix1,
        metadata.illuminant1,
        metadata.color_matrix2,
        GpuRenderColorMatrixSource::InverseColorMatrix2,
        metadata.illuminant2,
    )
    .or_else(|| {
        metadata
            .color_matrix2
            .map(|matrix| {
                (
                    matrix,
                    GpuRenderColorMatrixSource::InverseColorMatrix2,
                    metadata.illuminant2,
                )
            })
            .or_else(|| {
                metadata.color_matrix1.map(|matrix| {
                    (
                        matrix,
                        GpuRenderColorMatrixSource::InverseColorMatrix1,
                        metadata.illuminant1,
                    )
                })
            })
    })
}

fn select_d65_matrix(
    matrix1: Option<[f64; 9]>,
    source1: GpuRenderColorMatrixSource,
    illuminant1: Option<GpuRenderCalibrationIlluminant>,
    matrix2: Option<[f64; 9]>,
    source2: GpuRenderColorMatrixSource,
    illuminant2: Option<GpuRenderCalibrationIlluminant>,
) -> Option<(
    [f64; 9],
    GpuRenderColorMatrixSource,
    Option<GpuRenderCalibrationIlluminant>,
)> {
    if illuminant1 == Some(GpuRenderCalibrationIlluminant::D65) {
        if let Some(matrix) = matrix1 {
            return Some((matrix, source1, illuminant1));
        }
    }
    if illuminant2 == Some(GpuRenderCalibrationIlluminant::D65) {
        if let Some(matrix) = matrix2 {
            return Some((matrix, source2, illuminant2));
        }
    }
    None
}

fn multiply_3x3(a: [f64; 9], b: [f64; 9]) -> [f64; 9] {
    let mut out = [0.0_f64; 9];
    for row in 0..3 {
        for col in 0..3 {
            out[row * 3 + col] =
                a[row * 3] * b[col] + a[row * 3 + 1] * b[3 + col] + a[row * 3 + 2] * b[6 + col];
        }
    }
    out
}

fn invert_3x3(matrix: [f64; 9]) -> Option<[f64; 9]> {
    let m = matrix;
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let c10 = -(m[1] * m[8] - m[2] * m[7]);
    let c11 = m[0] * m[8] - m[2] * m[6];
    let c12 = -(m[0] * m[7] - m[1] * m[6]);
    let c20 = m[1] * m[5] - m[2] * m[4];
    let c21 = -(m[0] * m[5] - m[2] * m[3]);
    let c22 = m[0] * m[4] - m[1] * m[3];
    let determinant = m[0] * c00 + m[1] * c01 + m[2] * c02;

    if !determinant.is_finite() || determinant.abs() < 1.0e-12 {
        return None;
    }

    let inv_det = 1.0 / determinant;
    Some([
        c00 * inv_det,
        c10 * inv_det,
        c20 * inv_det,
        c01 * inv_det,
        c11 * inv_det,
        c21 * inv_det,
        c02 * inv_det,
        c12 * inv_det,
        c22 * inv_det,
    ])
}

fn f64_matrix_to_f32(matrix: [f64; 9]) -> [f32; 9] {
    matrix.map(|value| value as f32)
}
