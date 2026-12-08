// Cook-Torrance GGX PBR + 2048x2048 3x3 PCF Soft Shadows + Procedural Kitchen Materials + Linear Depth

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    cam_fwd: vec4<f32>,
    key_light_dir: vec4<f32>,
    burner_pos_power: vec4<f32>,
};

struct ObjectUniforms {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_params: vec4<f32>, // x = metallic, y = roughness, z = emissive, w = surface_style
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
    let biased_wp = wp.xyz + out.world_nrm * 0.0024;
    out.shadow_pos = scene.light_view_proj * vec4<f32>(biased_wp, 1.0);
    return out;
}

const PI: f32 = 3.14159265359;

fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndoth = max(dot(n, h), 0.0);
    let denom = (ndoth * ndoth * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 0.0001);
}

fn geometry_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 0.0001);
}

fn geometry_smith(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    return geometry_schlick_ggx(max(dot(n, v), 0.0), roughness)
         * geometry_schlick_ggx(max(dot(n, l), 0.0), roughness);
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
    // 1.0 = Butcher-block oak wood countertop
    if (style > 0.5 && style < 1.5) {
        let plank_idx = floor(wp.y * 24.0);
        let plank_var = fract(sin(plank_idx * 127.1 + floor(wp.x * 5.0) * 311.7) * 43758.5453);
        let grain = sin(wp.x * 55.0 + sin(wp.y * 140.0 + plank_idx * 3.1) * 1.6) * 0.5 + 0.5;
        let seam = smoothstep(0.0, 0.05, fract(wp.y * 24.0)) * smoothstep(0.0, 0.05, 1.0 - fract(wp.y * 24.0));
        return albedo * mix(0.86, 1.08, plank_var) * mix(0.93, 1.04, grain) * mix(0.78, 1.0, seam);
    }
    // 2.0 = Glazed ceramic subway tile backsplash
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
    // 3.0 = Ceramic kitchen floor tiles
    if (style > 2.5 && style < 3.5) {
        let u = fract(wp.x * 3.0);
        let v = fract(wp.y * 3.0);
        let grout = smoothstep(0.0, 0.03, u) * smoothstep(0.0, 0.03, 1.0 - u)
                  * smoothstep(0.0, 0.03, v) * smoothstep(0.0, 0.03, 1.0 - v);
        return mix(vec3<f32>(0.18, 0.18, 0.19), albedo, grout);
    }
    // 4.0 = Rich dark walnut wood grain (cutting board, floating shelf, tea drawer)
    if (style > 3.5 && style < 4.5) {
        let rings = sin(wp.x * 85.0 + sin(wp.y * 42.0 + wp.z * 30.0) * 2.2) * 0.5 + 0.5;
        return albedo * mix(0.84, 1.12, rings);
    }
    // 5.0 = Fine brushed stainless steel grain
    if (style > 4.5 && style < 5.5) {
        let brush = sin(wp.z * 320.0 + wp.y * 120.0) * 0.5 + 0.5;
        return albedo * mix(0.95, 1.05, brush);
    }
    // 7.0 = Artisan glazed ceramic / porcelain stoneware (subtle kiln variation)
    if (style > 6.5 && style < 7.5) {
        let speckle = fract(sin(dot(floor(wp * 260.0), vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
        let kiln_tone = 0.96 + 0.06 * smoothstep(0.0, 0.08, wp.z);
        return albedo * kiln_tone * mix(0.96, 1.03, speckle);
    }
    // 8.0 = Seasoned cast-iron micro-pebble grain
    if (style > 7.5 && style < 8.5) {
        let grain = fract(sin(dot(floor(wp * 420.0), vec3<f32>(39.346, 11.135, 83.155))) * 24634.6345);
        return albedo * mix(0.84, 1.18, grain);
    }
    // 9.0 = Woven linen kitchen towel fabric (crisp warp/weft weave + subtle double stripe)
    if (style > 8.5 && style < 9.5) {
        let warp = sin(wp.x * 380.0) * 0.5 + 0.5;
        let weft = sin(wp.y * 380.0) * 0.5 + 0.5;
        let weave = mix(0.88, 1.07, 0.5 * (warp + weft));
        let stripe = smoothstep(0.004, 0.001, abs(fract(wp.y * 14.0) - 0.5));
        let tinted = mix(albedo, vec3<f32>(0.68, 0.34, 0.24), stripe * 0.38);
        return tinted * weave;
    }
    // 10.0 = Porous kitchen sponge / soft floured pastry dough
    if (style > 9.5 && style < 10.5) {
        let pore = fract(sin(dot(floor(wp * 310.0), vec3<f32>(19.19, 47.73, 91.37))) * 43758.5453);
        let speck = smoothstep(0.18, 0.85, pore);
        return albedo * mix(0.84, 1.08, speck);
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
    let spec = (ndf * g * f) / max(4.0 * max(dot(n, v), 0.0) * max(dot(n, l), 0.0), 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * radiance * max(dot(n, l), 0.0);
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
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let raw_n = normalize(in.world_nrm);
    let n = select(-raw_n, raw_n, is_front);
    let v = normalize(scene.cam_pos.xyz - in.world_pos);
    let style = obj.pbr_params.w;
    let albedo = apply_procedural_surface(obj.base_color.rgb, in.world_pos, style);
    let metallic = clamp(obj.pbr_params.x, 0.0, 1.0);
    let roughness = clamp(obj.pbr_params.y, 0.06, 0.98);
    let emissive_scale = obj.pbr_params.z;
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // 1. Primary Warm Studio Key Light (with 3x3 PCF soft shadows)
    let shadow = sample_shadow_pcf(in.shadow_pos);
    let l_key = normalize(scene.key_light_dir.xyz);
    var lo = eval_pbr_light(n, v, l_key, vec3<f32>(2.85, 2.72, 2.52) * mix(0.15, 1.0, shadow), albedo, metallic, roughness, f0);

    // 2. Cool Daylight Window Fill Light
    let l_fill = normalize(vec3<f32>(-0.55, 0.68, 0.48));
    lo = lo + eval_pbr_light(n, v, l_fill, vec3<f32>(0.70, 0.80, 0.96), albedo, metallic, roughness, f0);

    // 3. Warm Under-Hood / Under-Cabinet Accent Light
    let l_rim = normalize(vec3<f32>(0.68, -0.25, 0.65));
    lo = lo + eval_pbr_light(n, v, l_rim, vec3<f32>(0.58, 0.50, 0.40), albedo, metallic, roughness, f0);

    // Dual-lobe glossy clearcoat highlight for glazed ceramics & porcelain (style 7.0)
    if (style > 6.5 && style < 7.5) {
        let coat_h = normalize(v + l_key);
        let coat_spec = distribution_ggx(n, coat_h, 0.065) * fresnel_schlick(max(dot(coat_h, v), 0.0), vec3<f32>(0.045));
        lo = lo + coat_spec * vec3<f32>(0.42, 0.40, 0.38) * max(dot(n, l_key), 0.0) * mix(0.25, 1.0, shadow);
    }

    // 4. Dynamic Glowing Induction Burner Point Light
    let b_power = scene.burner_pos_power.w;
    if (b_power > 0.02) {
        let to_burner = (scene.burner_pos_power.xyz + vec3<f32>(0.0, 0.0, 0.02)) - in.world_pos;
        let dist = length(to_burner);
        let atten = b_power / (1.0 + 18.0 * dist * dist);
        lo = lo + eval_pbr_light(n, v, to_burner / max(dist, 0.001), vec3<f32>(3.0, 0.55, 0.12) * atten, albedo, metallic, roughness, f0);
    }

    // Studio hemisphere IBL + countertop contact AO
    let sky_amb = mix(vec3<f32>(0.24, 0.21, 0.18), vec3<f32>(0.42, 0.44, 0.48), n.z * 0.5 + 0.5);
    let contact_ao = mix(0.72, 1.0, smoothstep(-0.01, 0.06, in.world_pos.z));
    let ambient = sky_amb * albedo * (1.0 - 0.55 * metallic) * contact_ao;

    var out_alpha = obj.base_color.a;
    var final_hdr = ambient + lo + albedo * emissive_scale;

    // 6.0 = Fresnel Translucent Architectural / Appliance Glass (fridge & microwave windows, glass shelves)
    if (style > 5.5 && style < 6.5) {
        let ndotv = abs(dot(n, v));
        let fres = 0.08 + 0.92 * pow(clamp(1.0 - ndotv, 0.0, 1.0), 4.0);
        let r_dir = reflect(-v, n);
        let env_refl = mix(vec3<f32>(0.36, 0.42, 0.48), vec3<f32>(1.15, 1.22, 1.30), clamp(r_dir.z * 0.5 + 0.5, 0.0, 1.0));
        final_hdr = mix(final_hdr * 0.55, env_refl + lo * 0.85, fres);
        out_alpha = clamp(mix(obj.base_color.a, 0.86, fres), 0.14, 0.92);
    }

    var color = aces_tonemap(final_hdr);
    color = pow(color, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(color, out_alpha);
}

@fragment
fn fs_depth(in: VsOut) -> @location(0) f32 {
    let rel = in.world_pos - scene.cam_pos.xyz;
    return max(0.0, dot(rel, normalize(scene.cam_fwd.xyz)));
}
