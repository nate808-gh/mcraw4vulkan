// Keep this 112-byte layout in sync with PreviewRenderConfig::to_uniform_bytes.
struct Params {
    frame_width: u32,
    frame_height: u32,
    output_width: u32,
    output_height: u32,
    bayer_pattern: u32,
    color_mode: u32,
    apply_srgb_transfer: u32,
    corrected: u32,
    black_levels: vec4<f32>,
    white_balance: vec3<f32>,
    white_level: f32,
    color_row0: vec3<f32>,
    sample_limit: f32,
    color_row1: vec3<f32>,
    color_row2: vec3<f32>,
};

// Bayer input is raster-order U16 packed two samples per word, low half first.
@group(0) @binding(0)
var<storage, read> input_words: array<u32>;

@group(0) @binding(4)
var<uniform> params: Params;

@group(0) @binding(5)
var preview_output: texture_storage_2d<rgba8unorm, write>;

fn clamp_coord(value: i32, upper: u32) -> u32 {
    if (value < 0) {
        return 0u;
    }
    let as_u = u32(value);
    if (as_u >= upper) {
        return upper - 1u;
    }
    return as_u;
}

fn cfa_position_index(x: u32, y: u32) -> u32 {
    return ((y & 1u) * 2u) + (x & 1u);
}

// Returns 0=R, 1=G, 2=B for the requested Bayer position.
fn color_at(x: u32, y: u32) -> u32 {
    let pos = cfa_position_index(x, y);
    if (params.bayer_pattern == 0u) {
        // RGGB
        if (pos == 0u) { return 0u; }
        if (pos == 3u) { return 2u; }
        return 1u;
    }
    if (params.bayer_pattern == 1u) {
        // BGGR
        if (pos == 0u) { return 2u; }
        if (pos == 3u) { return 0u; }
        return 1u;
    }
    if (params.bayer_pattern == 2u) {
        // GRBG
        if (pos == 1u) { return 0u; }
        if (pos == 2u) { return 2u; }
        return 1u;
    }
    // GBRG
    if (pos == 1u) { return 2u; }
    if (pos == 2u) { return 0u; }
    return 1u;
}

fn raw_sample(x: i32, y: i32) -> f32 {
    let cx = clamp_coord(x, params.frame_width);
    let cy = clamp_coord(y, params.frame_height);
    let pixel_index = cy * params.frame_width + cx;
    let word = input_words[pixel_index / 2u];
    var sample = word & 0xffffu;
    if ((pixel_index & 1u) == 1u) {
        sample = (word >> 16u) & 0xffffu;
    }
    let black = params.black_levels[cfa_position_index(cx, cy)];
    let denom = max(params.white_level - black, 1.0);
    let signal = clamp(f32(sample) - black, 0.0, max(params.sample_limit - black, denom));
    return signal / denom;
}

fn avg2(a: f32, b: f32) -> f32 {
    return (a + b) * 0.5;
}

fn avg4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    return (a + b + c + d) * 0.25;
}

fn demosaic_rgb(x: u32, y: u32) -> vec3<f32> {
    let xi = i32(x);
    let yi = i32(y);
    let center = raw_sample(xi, yi);
    let color = color_at(x, y);

    if (color == 0u) {
        let g = avg4(
            raw_sample(xi - 1, yi),
            raw_sample(xi + 1, yi),
            raw_sample(xi, yi - 1),
            raw_sample(xi, yi + 1),
        );
        let b = avg4(
            raw_sample(xi - 1, yi - 1),
            raw_sample(xi + 1, yi - 1),
            raw_sample(xi - 1, yi + 1),
            raw_sample(xi + 1, yi + 1),
        );
        return vec3<f32>(center, g, b);
    }

    if (color == 2u) {
        let g = avg4(
            raw_sample(xi - 1, yi),
            raw_sample(xi + 1, yi),
            raw_sample(xi, yi - 1),
            raw_sample(xi, yi + 1),
        );
        let r = avg4(
            raw_sample(xi - 1, yi - 1),
            raw_sample(xi + 1, yi - 1),
            raw_sample(xi - 1, yi + 1),
            raw_sample(xi + 1, yi + 1),
        );
        return vec3<f32>(r, g, center);
    }

    let red_horizontal = color_at(clamp_coord(xi - 1, params.frame_width), y) == 0u ||
        color_at(clamp_coord(xi + 1, params.frame_width), y) == 0u;
    var r = 0.0;
    var b = 0.0;
    if (red_horizontal) {
        r = avg2(
            raw_sample(xi - 1, yi),
            raw_sample(xi + 1, yi),
        );
        b = avg2(
            raw_sample(xi, yi - 1),
            raw_sample(xi, yi + 1),
        );
    } else {
        r = avg2(
            raw_sample(xi, yi - 1),
            raw_sample(xi, yi + 1),
        );
        b = avg2(
            raw_sample(xi - 1, yi),
            raw_sample(xi + 1, yi),
        );
    }
    return vec3<f32>(r, center, b);
}

fn preview_uses_downscale(out_width: u32, out_height: u32) -> bool {
    return out_width < params.frame_width || out_height < params.frame_height;
}

fn bayer_cell_origin(coord: u32, upper: u32) -> u32 {
    if (upper <= 1u) {
        return 0u;
    }
    var base = coord;
    if (base + 1u >= upper) {
        base = upper - 2u;
    }
    return base & 0xfffffffeu;
}

fn bayer_sample_rgb_contribution(x: u32, y: u32, sample: f32) -> vec3<f32> {
    let color = color_at(x, y);
    if (color == 0u) {
        return vec3<f32>(sample, 0.0, 0.0);
    }
    if (color == 2u) {
        return vec3<f32>(0.0, 0.0, sample);
    }
    return vec3<f32>(0.0, sample, 0.0);
}

fn bayer_sample_rgb_count(x: u32, y: u32) -> vec3<f32> {
    let color = color_at(x, y);
    if (color == 0u) {
        return vec3<f32>(1.0, 0.0, 0.0);
    }
    if (color == 2u) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

fn bayer_cell_rgb(x: u32, y: u32) -> vec3<f32> {
    let x0 = bayer_cell_origin(x, params.frame_width);
    let y0 = bayer_cell_origin(y, params.frame_height);
    let x1 = min(x0 + 1u, params.frame_width - 1u);
    let y1 = min(y0 + 1u, params.frame_height - 1u);

    let s00 = raw_sample(i32(x0), i32(y0));
    let s10 = raw_sample(i32(x1), i32(y0));
    let s01 = raw_sample(i32(x0), i32(y1));
    let s11 = raw_sample(i32(x1), i32(y1));

    let sum =
        bayer_sample_rgb_contribution(x0, y0, s00) +
        bayer_sample_rgb_contribution(x1, y0, s10) +
        bayer_sample_rgb_contribution(x0, y1, s01) +
        bayer_sample_rgb_contribution(x1, y1, s11);
    let counts =
        bayer_sample_rgb_count(x0, y0) +
        bayer_sample_rgb_count(x1, y0) +
        bayer_sample_rgb_count(x0, y1) +
        bayer_sample_rgb_count(x1, y1);
    return sum / max(counts, vec3<f32>(1.0));
}

fn camera_to_linear_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(params.color_row0, rgb),
        dot(params.color_row1, rgb),
        dot(params.color_row2, rgb),
    );
}

fn srgb_oetf_one(linear: f32) -> f32 {
    if (linear <= 0.0031308) {
        return 12.92 * linear;
    }
    return 1.055 * pow(linear, 1.0 / 2.4) - 0.055;
}

fn srgb_oetf(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_oetf_one(rgb.x),
        srgb_oetf_one(rgb.y),
        srgb_oetf_one(rgb.z),
    );
}

fn render_preview_rgb(rgb: vec3<f32>) -> vec3<f32> {
    let balanced = min(rgb * params.white_balance, vec3<f32>(1.0));

    let linear = clamp(camera_to_linear_srgb(balanced), vec3<f32>(0.0), vec3<f32>(1.0));
    if (params.apply_srgb_transfer == 0u) {
        return linear;
    }
    return srgb_oetf(linear);
}

fn scaled_source_coord(out_coord: u32, out_size: u32, source_size: u32) -> u32 {
    let source = floor((f32(out_coord) + 0.5) * f32(source_size) / f32(out_size));
    let source_u = u32(source);
    if (source_u >= source_size) {
        return source_size - 1u;
    }
    return source_u;
}

@compute @workgroup_size(16, 16, 1)
fn preview_main(@builtin(global_invocation_id) global_invocation_id: vec3<u32>) {
    let out_width = params.output_width;
    let out_height = params.output_height;
    let out_x = global_invocation_id.x;
    let out_y = global_invocation_id.y;
    if (out_x >= out_width || out_y >= out_height) {
        return;
    }

    let src_x = scaled_source_coord(out_x, out_width, params.frame_width);
    let src_y = scaled_source_coord(out_y, out_height, params.frame_height);
    var camera_rgb: vec3<f32>;
    if (params.corrected != 0u && preview_uses_downscale(out_width, out_height)) {
        camera_rgb = bayer_cell_rgb(src_x, src_y);
    } else {
        camera_rgb = demosaic_rgb(src_x, src_y);
    }
    let rgb = render_preview_rgb(camera_rgb);

    textureStore(
        preview_output,
        vec2<i32>(i32(out_x), i32(out_y)),
        vec4<f32>(rgb, 1.0),
    );
}
