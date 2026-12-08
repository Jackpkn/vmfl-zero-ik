// Cook-Torrance GGX PBR + 2048x2048 3x3 PCF Soft Shadows + Procedural Kitchen Materials + Linear Depth

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    cam_fwd: vec4<f32>,
    key_light_dir: vec4<f32>,      // normalized direction FROM surface TO key light
    burner_pos_power: vec4<f32>,   // xyz = induction burner world pos, w = burner power [0..1]
};

struct ObjectUniforms {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,       // inverse-transpose upper-3x3 in 4x4
    base_color: vec4<f32>,         // rgba
    pbr_params: vec4<f32>,         // x = metallic, y = roughness, z = emissive, w = surface_style
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var<uniform> obj: ObjectUniforms;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct ShadowOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_shadow(in: VertexIn) -> ShadowOut {
    var out: ShadowOut;
    let world_pos = obj.model * vec4<f32>(in.pos, 1.0);
    out.clip_pos = scene.light_view_proj * world_pos;
    return out;
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) shadow_pos: vec4<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VsOut {
    var out: VsOut;
    let wp = obj.model * vec4<f32>(in.pos, 1.0);
    out.world_pos = wp.xyz;
    let wn = (obj.normal_mat * vec4<f32>(in.normal, 0.0)).xyz;
    out.world_nrm = normalize(wn);
    out.clip_pos = scene.view_proj * wp;
    // Slight normal offset bias prevents shadow acne on thin stove/kettle walls
    let biased_wp = wp.xyz + out.world_nrm * 0.0022;
    out.shadow_pos = scene.light_view_proj * vec4<f32>(biased_wp, 1.0);
    return out;
}

const PI: f32 = 3.14159265359;

fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndoth = max(dot(n, h), 0.0);
    let ndoth2 = ndoth * ndoth;
    let denom = (ndoth2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 0.0001);
}

fn geometry_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 0.0001);
}

fn geometry_smith(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    let ndotv = max(dot(n, v), 0.0);
    let ndotl = max(dot(n, l), 0.0);
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn sample_shadow_pcf(shadow_pos: vec4<f32>) -> f32 {
    let ndc = shadow_pos.xyz / max(shadow_pos.w, 0.0001);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let texel = 1.0 / 2048.0;
    var vis = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let off = vec2<f32>(f32(dx), f32(dy)) * texel * 1.35;
            vis = vis + textureSampleCompare(shadow_map, shadow_sampler, uv + off, ndc.z - 0.0006);
        }
    }
    return vis / 9.0;
}

fn apply_procedural_surface(albedo: vec3<f32>, wp: vec3<f32>, style: f32) -> vec3<f32> {
    // style 1.0 = Butcher-block oak wood grain countertop / cutting board
    if (style > 0.5 && style < 1.5) {
        let plank_idx = floor(wp.y * 24.0);
        let plank_var = fract(sin(plank_idx * 127.1 + floor(wp.x * 5.0) * 311.7) * 43758.5453);
        let grain = sin(wp.x * 55.0 + sin(wp.y * 140.0 + plank_idx * 3.1) * 1.6) * 0.5 + 0.5;
        let seam = smoothstep(0.0, 0.05, fract(wp.y * 24.0)) * smoothstep(0.0, 0.05, 1.0 - fract(wp.y * 24.0));
        let tint = mix(0.86, 1.08, plank_var) * mix(0.93, 1.04, grain);
        return albedo * tint * mix(0.76, 1.0, seam);
    }
    // style 2.0 = Subway tile kitchen backsplash
    if (style > 1.5 && style < 2.5) {
        let row = floor(wp.z * 14.0);
        let shift = (row - 2.0 * floor(row * 0.5)) * 0.5;
        let u = fract(wp.y * 7.0 + shift);
        let v = fract(wp.z * 14.0);
        let grout = smoothstep(0.0, 0.045, u) * smoothstep(0.0, 0.045, 1.0 - u)
                  * smoothstep(0.0, 0.06, v) * smoothstep(0.0, 0.06, 1.0 - v);
        let tile_tone = 0.96 + 0.04 * fract(sin(row * 91.7 + floor(wp.y * 7.0 + shift) * 17.3) * 1919.1);
        return mix(vec3<f32>(0.68, 0.67, 0.65), albedo * tile_tone, grout);
    }
    // style 3.0 = Dark ceramic kitchen floor tiles
    if (style > 2.5 && style < 3.5) {
        let u = fract(wp.x * 3.0);
        let v = fract(wp.y * 3.0);
        let grout = smoothstep(0.0, 0.03, u) * smoothstep(0.0, 0.03, 1.0 - u)
                  * smoothstep(0.0, 0.03, v) * smoothstep(0.0, 0.03, 1.0 - v);
        return mix(vec3<f32>(0.18, 0.18, 0.19), albedo, grout);
    }
    return albedo;
}

fn eval_pbr_light(
    n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>,
    albedo: vec3<f32>, metallic: f32, roughness: f32, f0: vec3<f32>
) -> vec3<f32> {
    let h = normalize(v + l);
    let ndf = distribution_ggx(n, h, roughness);
    let g = geometry_smith(n, v, l, roughness);
    let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
    let num = ndf * g * f;
    let denom = max(4.0 * max(dot(n, v), 0.0) * max(dot(n, l), 0.0), 0.001);
    let spec = num / denom;
    let ks = f;
    let kd = (vec3<f32>(1.0) - ks) * (1.0 - metallic);
    let ndotl = max(dot(n, l), 0.0);
    return (kd * albedo / PI + spec) * radiance * ndotl;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_nrm);
    let v = normalize(scene.cam_pos.xyz - in.world_pos);
    let albedo = apply_procedural_surface(obj.base_color.rgb, in.world_pos, obj.pbr_params.w);
    let metallic = clamp(obj.pbr_params.x, 0.0, 1.0);
    let roughness = clamp(obj.pbr_params.y, 0.06, 0.98);
    let emissive_scale = obj.pbr_params.z;

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // 1. Primary Warm Kitchen Key Light (with 3x3 PCF soft shadows!)
    let shadow = sample_shadow_pcf(in.shadow_pos);
    let l_key = normalize(scene.key_light_dir.xyz);
    let key_radiance = vec3<f32>(2.85, 2.72, 2.52) * mix(0.14, 1.0, shadow);
    var lo = eval_pbr_light(n, v, l_key, key_radiance, albedo, metallic, roughness, f0);

    // 2. Cool Kitchen Window Bounce Fill Light (from -X, +Y side)
    let l_fill = normalize(vec3<f32>(-0.55, 0.68, 0.48));
    lo = lo + eval_pbr_light(n, v, l_fill, vec3<f32>(0.68, 0.78, 0.94), albedo, metallic, roughness, f0);

    // 3. Under-Cabinet Warm Rim Light (from +X backsplash side)
    let l_rim = normalize(vec3<f32>(0.70, -0.20, 0.68));
    lo = lo + eval_pbr_light(n, v, l_rim, vec3<f32>(0.55, 0.48, 0.40), albedo, metallic, roughness, f0);

    // 4. Dynamic Induction Burner Point Glow (casts warm red-orange glow onto kettle & counter when ON!)
    let b_power = scene.burner_pos_power.w;
    if (b_power > 0.02) {
        let to_burner = (scene.burner_pos_power.xyz + vec3<f32>(0.0, 0.0, 0.02)) - in.world_pos;
        let dist = length(to_burner);
        let atten = b_power / (1.0 + 18.0 * dist * dist);
        let l_burn = to_burner / max(dist, 0.001);
        lo = lo + eval_pbr_light(n, v, l_burn, vec3<f32>(3.2, 0.65, 0.14) * atten, albedo, metallic, roughness, f0);
    }

    // Hemisphere studio ambient + soft contact AO near countertop z = 0
    let hemi_t = n.z * 0.5 + 0.5;
    let sky_amb = mix(vec3<f32>(0.24, 0.21, 0.18), vec3<f32>(0.42, 0.44, 0.48), hemi_t);
    let contact_ao = mix(0.72, 1.0, smoothstep(-0.01, 0.06, in.world_pos.z));
    let ambient = sky_amb * albedo * (1.0 - 0.55 * metallic) * contact_ao;

    let emissive = albedo * emissive_scale;
    var color = ambient + lo + emissive;
    color = aces_tonemap(color);
    // Linear -> sRGB gamma
    color = pow(color, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(color, obj.base_color.a);
}

// Fast metric camera-ray depth fragment shader for offscreen RGB-D perception (< 1ms on M4!)
@fragment
fn fs_depth(in: VsOut) -> @location(0) f32 {
    let rel = in.world_pos - scene.cam_pos.xyz;
    // Exact depth along camera optical forward axis (matches pinhole z_cam!)
    return max(0.0, dot(rel, normalize(scene.cam_fwd.xyz)));
}
