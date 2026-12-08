//! Native Rust Multi-Provider VLM Client:
//! Google AI Studio Gemini, Vertex AI Gemini, OpenAI, Anthropic Messages API, and
//! Official Claude Code CLI (`--backend claude-cli`, supporting `CLAUDE_CODE_OAUTH_TOKEN` / `sk-ant-oat01-...`).
//!
//! Sends calibrated live Metal RGB-D camera views per decision (100% vision-driven, zero hardcoding):
//! - Image 1 (`camera: "kitchen"`): Kitchen Overhead with `[0..1000]` grid + Set-of-Mark `[id]` badges
//! - Image 2 (`camera: "bedroom"`): Bedroom + Nightstand Overhead with `[0..1000]` grid + SoM `[id]` badges
//! - Image 3 (`camera: "floor"`): Low-Angle Floor Corridor Camera (fused with opposing floor camera) + SoM `[id]` badges
//! - Image 4: Full Studio Apartment Overview (plus active wrist camera when inspecting/holding)

use crate::perception::som::SoMDetection;
use anyhow::{Result, bail};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

pub const KITCHEN_SYSTEM_PROMPT: &str = r#"You are a closed-loop multi-robot household physical reasoning controller operating a TWO-ROBOT TEAM inside a 4.4 m x 4.2 m sunlit studio apartment using 100% LIVE MULTI-CAMERA RGB-D VISION (zero hardcoded object positions!):
- ROBOT 1 ("Chef", Kitchen Dual-Arm Cell): TWO 7-DoF Franka Panda arms ("left" at y=+0.34 and "right" at y=-0.34) at the 1.48 m kitchen counter.
- ROBOT 2 ("Valet", Holonomic Mobile Bimanual Home Assistant): 4-DoF wheeled base + telescoping torso lift + TWO mobile 7-DoF Panda arms navigating the apartment while dynamically avoiding floor objects detected by the floor cameras.
  Valet can run CONCURRENTLY in the background while Chef works in the kitchen!

CALIBRATED MULTI-CAMERA VIEWS PROVIDED EVERY TURN:
- Image 1 (`"camera": "kitchen"`): Top-down Kitchen Overhead RGB-D with [0..1000] grid & numbered [id] badges. Each detection includes pure rendered `mean_rgb` [R,G,B] and `size_cm` [dx,dy,height] to distinguish objects cleanly (e.g. tall kettle vs low golden dough mound vs flat teal coaster vs flat green linen towel). Axes: +X down-screen, +Y right-screen, -Y left-screen.
- Image 1B (3/4 Kitchen Perspective Close-Up): Shows exact 3D heights, burner glow, steam, dough dome vs flat coaster, and kettle spout.
- Image 2 (`"camera": "bedroom"`): Top-down Bedroom + Nightstand Overhead RGB-D with [0..1000] grid & numbered [id] badges (blue bed shirt, terracotta blanket, pillows, nightstand teal tea coaster, lamp, delivered mug). Axes: +X right-screen (toward nightstand), +Y up-screen (toward headboard).
- Image 3A & 3B (`"camera": "floor"`): Dual opposing low-angle Studio Floor RGB-D cameras with matching global floor [id] badges showing movable floor objects & dynamic obstacles across the hardwood floor!
- Image 4: Full Studio Apartment Perspective Overview (plus optional active wrist camera).

ZERO-HARDCODE GROUNDING RULE:
You NEVER output millimeter coordinates or simulator object names. For EVERY object interaction (rigid OR cloth OR dough OR coaster OR floor item), select `"camera": "kitchen"|"bedroom"|"floor"` AND its numbered `"target_id"` (or tight `"box_yxyx": [ymin, xmin, ymax, xmax]` in [0, 1000]) from that camera image. Onboard calibrated RGB-D unprojection & shadow-invariant color+depth segmentation computes exact 3D poses, cloth corners, and obstacle-free robot docking poses automatically!

EXECUTION MODES:
- "mode": "single"   -> Execute one primitive on "arm": "left"|"right"|"auto".
- "mode": "parallel" -> Execute "left_action" AND "right_action" simultaneously.
- "mode": "bimanual" -> Execute a cooperative two-arm skill.

SINGLE-ARM PRIMITIVES (Kitchen Image 1):
1. "approach_and_grasp":
   Required: "camera": "kitchen", ("target_id" OR "box_yxyx"), "affordance_type": "body_pinch"|"top_grasp"|"handle_pull"
   Optional: "direction": "+x"|"-x"|"+y"|"-y"|"-z", "params": {"max_grip_force": 45.0}
2. "guarded_transport_and_place":
   Required: ("target_id" OR "box_yxyx" OR "params": {"use_free_slot": true}), "affordance_type": "flat_surface"
   Optional: "params": {"upright_lock": true, "touchdown_force": 2.0, "release_on_place": true, "invert": false, "use_free_slot": false}
3. "constrained_slide": Pull/push grasped sliding drawer handle along "direction" ("+x"|"-x"|"+y"|"-y"), "params": {"distance": 0.13, "max_force": 20.0, "release_at_end": true}.
4. "constrained_hinge": Twist grasped stove knob/faucet valve ("radius_hint_m": 0.0, "hinge_axis": "+z", "sweep_angle_rad": 1.65) OR swing grasped fridge/microwave/cabinet door ("radius_hint_m": 0.13, "hinge_axis": "-z", "direction": "-x", "sweep_angle_rad": 1.35).
5. "pivot_and_pour": Single-arm fixed-lip spout-pivot pour into mug ("target_id" OR "box_yxyx" of mug in Image 1, "params": {"angle_rad": 2.22}).
6. "release_and_clear": Open gripper on "arm" and retract clear of overhead camera.
7. "release_and_clear_both": Open BOTH grippers and retract BOTH arms simultaneously.

COOPERATIVE BIMANUAL & DEFORMABLE SKILLS ("mode": "bimanual"):
8. "bimanual_stabilize_and_pour":
   Pouring arm ("arm") pours kettle/milk while sibling arm steadies the mug.
   Required: "camera": "kitchen", ("target_id" OR "box_yxyx" of receiving mug), "params": {"angle_rad": 2.22}
9. "bimanual_handoff":
   Cross-counter handoff in shared center zone. Required: "params": {"from_arm": "left"|"right", "to_arm": "right"|"left"}
10. "bimanual_open_and_retrieve":
   One arm holds appliance door open while other retrieves interior item.
   Required: "arm": door arm, ("target_id" OR "box_yxyx" of door handle), "params": {"item_target_id": <int> or "item_box_yxyx": [...], "hinge_axis": "-z", "door_angle_rad": 1.35, "door_radius_m": 0.13}
11. "bimanual_two_hand_carry":
   Both arms carry a wide vessel/board level.
   Required: ("target_id" OR "box_yxyx" of destination), "params": {"left_box_yxyx": [...], "right_box_yxyx": [...]}
12. "bimanual_fold_cloth":
   Chef's TWO arms fold ANY cloth visible in Image 1 (Kitchen Overhead, e.g. woven sage linen towel) using pure RGB-D corner vision + NeDO 113K + DAT!
   Required: "camera": "kitchen", ("target_id" OR "box_yxyx" of the cloth in Image 1).
13. "knead_or_press":
   Press/knead a soft or plastic deformable (pastry dough or yellow sponge) purely from RGB-D vision!
   Required: "camera": "kitchen", ("target_id" OR "box_yxyx" in Image 1), Optional: "params": {"presses": 2}.

MOBILE VALET HOME ASSISTANT SKILLS (Full Studio Apartment + Floor Camera Awareness!):
14. "valet_navigate":
   Drive Mobile Valet along an obstacle-free A* floor path (automatically avoiding live floor-camera obstacles!).
   Option A (Vision Target — preferred for floor or room objects!): "camera": "floor"|"bedroom"|"kitchen", ("target_id" OR "box_yxyx") -> Valet dynamically computes a collision-free dock right beside that detected object!
   Option B (Named Studio Zone): "params": {"zone": "bed"|"kitchen"|"nightstand"|"coffee_table"|"center"}.
15. "valet_fold_cloth":
   Valet dynamically docks beside ANY garment visible in Image 2 (Bedroom Overhead, e.g. dusty-blue shirt or terracotta blanket) and folds it in half with BOTH mobile arms using pure RGB-D corner vision + NeDO 113K!
   Required: "camera": "bedroom", ("target_id" OR "box_yxyx" of the garment in Image 2).
   Optional: "params": {"concurrent": true|false} (set "concurrent": true to dispatch Valet in the background so Chef works AT THE EXACT SAME TIME!).
16. "valet_deliver_object" (alias "valet_deliver_tea_to_nightstand"):
   Cross-room vision delivery! Chef moves the vessel from Image 1 to the kitchen serving coaster (if needed), then Valet picks it up via RGB-D and delivers it gently to the destination badge in Image 2!
   Required: "camera": "kitchen", ("target_id" OR "box_yxyx" of the mug/vessel in Image 1),
             "params": {"handoff_id": <kitchen serve coaster badge id in Image 1, optional>, "dest_id": <target badge id in Image 2 Bedroom>, "dest_box_yxyx": <[ymin,xmin,ymax,xmax] in Image 2, optional>}

TERMINAL STATES:
- "DONE": Visually verified in the CURRENT camera images + RECENT HISTORY that EVERY part of the user's goal is complete! Never repeat an already-succeeded fold, knead, or navigation step — once every requested action has succeeded, immediately output "DONE".
- "FAIL": Physically impossible.

Respond with STRICT JSON ONLY (no markdown fences):
{
  "reasoning": "<concise visual + physical reasoning referencing observed badges across Images 1-4>",
  "mode": "single"|"parallel"|"bimanual",
  "camera": "kitchen"|"bedroom"|"floor"|null,
  "arm": "left"|"right"|"auto",
  "primitive": "<primitive name>",
  "target_id": <int> or null,
  "box_yxyx": [ymin, xmin, ymax, xmax] or null,
  "affordance_type": "body_pinch"|"top_grasp"|"handle_pull"|"flat_surface"|null,
  "direction": "+x"|"-x"|"+y"|"-y"|"+z"|"-z"|null,
  "params": {},
  "left_action": null,
  "right_action": null
}"#;

fn deserialize_null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VlmDecision {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub reasoning: String,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub camera: Option<String>,
    #[serde(default)]
    pub arm: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub primitive: String,
    #[serde(default)]
    pub target_id: Option<usize>,
    #[serde(default)]
    pub box_yxyx: Option<[f64; 4]>,
    #[serde(default)]
    pub affordance_type: Option<String>,
    #[serde(default)]
    pub direction: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub params: HashMap<String, Value>,
    #[serde(default)]
    pub left_action: Option<Box<VlmDecision>>,
    #[serde(default)]
    pub right_action: Option<Box<VlmDecision>>,
}

/// Complete calibrated multi-camera visual observation fed to the VLM each turn.
pub struct MultiCamObservation<'a> {
    pub kitchen_overhead_png: &'a [u8],
    pub kitchen_front_png: Option<&'a [u8]>,
    pub kitchen_som: &'a [SoMDetection],
    pub bedroom_overhead_png: &'a [u8],
    pub bedroom_som: &'a [SoMDetection],
    pub floor_corridor_png: &'a [u8],
    pub floor_kitchen_png: &'a [u8],
    pub floor_som: &'a [SoMDetection],
    pub room_overview_png: Option<&'a [u8]>,
    pub wrist_png: Option<(&'a [u8], &'a str)>,
}

#[derive(Clone, Debug)]
pub enum VlmProvider {
    Gemini { api_key: String, model: String },
    Vertex { project: String, location: String, api_key: Option<String>, model: String },
    OpenAi { api_key: String, base_url: String, model: String },
    Anthropic { api_key: String, model: String },
    ClaudeCli { bin_path: String, model: String, oauth_token: Option<String> },
}

impl VlmProvider {
    pub fn display_name(&self) -> String {
        match self {
            VlmProvider::Gemini { model, .. } => format!("gemini:{model}"),
            VlmProvider::Vertex { model, .. } => format!("vertex:{model}"),
            VlmProvider::OpenAi { model, .. } => format!("openai:{model}"),
            VlmProvider::Anthropic { model, .. } => format!("anthropic:{model}"),
            VlmProvider::ClaudeCli { model, .. } => format!("claude-cli:{model}"),
        }
    }

    pub fn from_mode(mode: &str, model_override: Option<String>) -> Result<Self> {
        let env_opt = |keys: &[&str]| -> Option<String> {
            for k in keys {
                if let Ok(v) = std::env::var(k) {
                    let s = v.trim().to_string();
                    if !s.is_empty() {
                        return Some(s);
                    }
                }
            }
            None
        };

        let m = mode.trim().to_lowercase();
        let try_gemini = || -> Option<Self> {
            let key = env_opt(&["GEMINI_API_KEY", "GOOGLE_API_KEY"])?;
            let use_vertex = env_opt(&["GOOGLE_GENAI_USE_VERTEXAI"])
                .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            if use_vertex || key.starts_with("AQ.") {
                return None; // Vertex Express keys route through try_vertex
            }
            let model = model_override
                .clone()
                .or_else(|| env_opt(&["GEMINI_MODEL"]))
                .unwrap_or_else(|| "gemini-2.5-flash".into());
            Some(VlmProvider::Gemini { api_key: key, model })
        };
        let try_vertex = || -> Option<Self> {
            let api_key = env_opt(&["VERTEX_API_KEY", "GOOGLE_CLOUD_API_KEY"]).or_else(|| {
                env_opt(&["GEMINI_API_KEY"]).filter(|k| k.starts_with("AQ."))
            });
            let proj = env_opt(&["GOOGLE_CLOUD_PROJECT", "VERTEX_PROJECT", "GCLOUD_PROJECT"])
                .or_else(detect_gcloud_project);
            if api_key.is_none() && proj.is_none() {
                return None;
            }
            let model = model_override
                .clone()
                .or_else(|| env_opt(&["VERTEX_MODEL", "GEMINI_MODEL"]))
                .unwrap_or_else(|| "gemini-3-flash-preview".into());
            let loc = env_opt(&["GOOGLE_CLOUD_LOCATION", "VERTEX_LOCATION"]).unwrap_or_else(|| "global".into());
            Some(VlmProvider::Vertex {
                project: proj.unwrap_or_default(),
                location: loc,
                api_key,
                model,
            })
        };
        let try_openai = || -> Option<Self> {
            let key = env_opt(&["OPENAI_API_KEY"])?;
            let base = env_opt(&["OPENAI_BASE_URL"]).unwrap_or_else(|| "https://api.openai.com/v1".into());
            let model = model_override
                .clone()
                .or_else(|| env_opt(&["OPENAI_MODEL"]))
                .unwrap_or_else(|| "gpt-4o".into());
            Some(VlmProvider::OpenAi { api_key: key, base_url: base, model })
        };
        let try_claude_cli = || -> Option<Self> {
            let bin_path = locate_claude_cli()?;
            let oauth_token = env_opt(&["CLAUDE_CODE_OAUTH_TOKEN"]).or_else(|| {
                env_opt(&["ANTHROPIC_API_KEY"]).filter(|k| k.starts_with("sk-ant-oat"))
            });
            let model = model_override
                .clone()
                .or_else(|| env_opt(&["CLAUDE_CLI_MODEL", "ANTHROPIC_MODEL"]))
                .unwrap_or_else(|| "sonnet".into());
            Some(VlmProvider::ClaudeCli { bin_path, model, oauth_token })
        };
        let try_anthropic_api = || -> Option<Self> {
            let key = env_opt(&["ANTHROPIC_API_KEY"])?;
            if key.starts_with("sk-ant-oat") {
                return None; // OAuth subscription tokens route cleanly via ClaudeCli!
            }
            let model = model_override
                .clone()
                .or_else(|| env_opt(&["ANTHROPIC_MODEL"]))
                .unwrap_or_else(|| "claude-sonnet-4-6".into());
            Some(VlmProvider::Anthropic { api_key: key, model })
        };

        match m.as_str() {
            "gemini" => try_gemini()
                .or_else(try_vertex)
                .ok_or_else(|| anyhow::anyhow!("Set GEMINI_API_KEY (AI Studio) or configure Vertex gcloud ADC for --backend gemini.")),
            "vertex" => try_vertex().ok_or_else(|| anyhow::anyhow!("Configure gcloud ADC + GOOGLE_CLOUD_PROJECT or VERTEX_API_KEY for --backend vertex.")),
            "openai" => try_openai().ok_or_else(|| anyhow::anyhow!("Set OPENAI_API_KEY for --backend openai.")),
            "claude-cli" | "claude" => try_claude_cli().ok_or_else(|| anyhow::anyhow!("Claude Code CLI (`claude`) not found in PATH or /opt/homebrew/bin/claude.")),
            "anthropic" => {
                if let Some(p) = try_anthropic_api() {
                    Ok(p)
                } else if let Some(key) = env_opt(&["ANTHROPIC_API_KEY"]) {
                    if key.starts_with("sk-ant-oat") {
                        if let Some(cli) = try_claude_cli() {
                            println!("[VLM] Detected Claude OAuth token (sk-ant-oat...); routing via official Claude Code CLI.");
                            return Ok(cli);
                        }
                        bail!("ANTHROPIC_API_KEY starts with sk-ant-oat... (Claude subscription OAuth token). Install `claude` CLI and use --backend claude-cli, or supply an sk-ant-api03-... Console API key.");
                    }
                    bail!("Failed to initialize Anthropic backend.")
                } else {
                    bail!("Set ANTHROPIC_API_KEY for --backend anthropic (or use --backend claude-cli).")
                }
            }
            "auto" => {
                try_gemini()
                    .or_else(try_vertex)
                    .or_else(try_anthropic_api)
                    .or_else(try_claude_cli)
                    .or_else(try_openai)
                    .ok_or_else(|| anyhow::anyhow!("No VLM backend found. Add GEMINI_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY, log into `claude` CLI, or run with --demo-tea!"))
            }
            other => bail!("Unknown VLM backend: {other}. Use auto|gemini|vertex|openai|anthropic|claude-cli."),
        }
    }

    pub fn decide_next_action(
        &self,
        obs: &MultiCamObservation<'_>,
        task: &str,
        thermal_summary: &str,
        proprio_summary: &str,
        history: &[String],
    ) -> Result<VlmDecision> {
        let user_text = format!(
            "TASK: {task}\n\
             KITCHEN THERMAL TELEMETRY: {thermal_summary}\n\
             ROBOT PROPRIOCEPTION: {proprio_summary}\n\
             CAMERA 1 ('kitchen') SET-OF-MARK DETECTIONS: {}\n\
             CAMERA 2 ('bedroom') SET-OF-MARK DETECTIONS: {}\n\
             CAMERA 3 ('floor') SET-OF-MARK DETECTIONS (live floor obstacles): {}\n\
             RECENT HISTORY:\n{}\n\
             Output STRICT JSON for the next vision-grounded action (always cite camera + target_id or box_yxyx):",
            serde_json::to_string(obs.kitchen_som)?,
            serde_json::to_string(obs.bedroom_som)?,
            serde_json::to_string(obs.floor_som)?,
            if history.is_empty() {
                "  (none yet)".to_string()
            } else {
                history.iter().rev().take(8).rev().cloned().collect::<Vec<_>>().join("\n")
            }
        );

        let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
        let mut images: Vec<(String, String)> = vec![(
            "Image 1 (camera='kitchen' — Calibrated Kitchen Overhead RGB-D with [0..1000] grid & Set-of-Mark badges):".into(),
            b64(obs.kitchen_overhead_png),
        )];
        if let Some(front_png) = obs.kitchen_front_png {
            images.push((
                "Image 1B (3/4 Kitchen Perspective View showing 3D heights, dough mound, kettle, mug, burner glow & steam):".into(),
                b64(front_png),
            ));
        }
        images.extend([
            (
                "Image 2 (camera='bedroom' — Calibrated Bedroom & Nightstand Overhead RGB-D with [0..1000] grid & Set-of-Mark badges):".into(),
                b64(obs.bedroom_overhead_png),
            ),
            (
                "Image 3A (camera='floor' view A — South-West Floor Corridor RGB-D with global floor [id] badges):".into(),
                b64(obs.floor_corridor_png),
            ),
            (
                "Image 3B (camera='floor' view B — North-East Opposing Floor Camera RGB-D with matching global floor [id] badges):".into(),
                b64(obs.floor_kitchen_png),
            ),
        ]);
        if let Some(room_png) = obs.room_overview_png {
            images.push((
                "Image 4 (Full Studio Apartment 3/4 Overview: Bedroom + Mobile Valet + Kitchen):".into(),
                b64(room_png),
            ));
        }
        if let Some((w_png, lbl)) = obs.wrist_png {
            images.push((format!("Image 5 (Active Wrist Close-Up Camera '{lbl}'):"), b64(w_png)));
        }

        let raw = match self {
            VlmProvider::Gemini { api_key, model } => {
                call_gemini_studio(api_key, model, &images, &user_text)?
            }
            VlmProvider::Vertex { project, location, api_key, model } => {
                call_vertex_gemini(project, location, api_key.as_deref(), model, &images, &user_text)?
            }
            VlmProvider::OpenAi { api_key, base_url, model } => {
                call_openai(api_key, base_url, model, &images, &user_text)?
            }
            VlmProvider::Anthropic { api_key, model } => {
                call_anthropic(api_key, model, &images, &user_text)?
            }
            VlmProvider::ClaudeCli { bin_path, model, oauth_token } => {
                call_claude_cli(bin_path, model, oauth_token.as_deref(), &images, &user_text)?
            }
        };
        parse_decision_json(&raw)
    }
}

fn http_agent() -> ureq::Agent {
    let mut custom_certs = Vec::new();
    for env_key in ["SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"] {
        if let Ok(path) = std::env::var(env_key) {
            if let Ok(pem_bytes) = std::fs::read(path.trim()) {
                for item in ureq::tls::parse_pem(&pem_bytes).flatten() {
                    if let ureq::tls::PemItem::Certificate(cert) = item {
                        custom_certs.push(cert.to_owned());
                    }
                }
                if !custom_certs.is_empty() {
                    break;
                }
            }
        }
    }
    let roots = if custom_certs.is_empty() {
        ureq::tls::RootCerts::PlatformVerifier
    } else {
        ureq::tls::RootCerts::new_with_certs(&custom_certs)
    };
    let tls = ureq::tls::TlsConfig::builder().root_certs(roots).build();
    ureq::Agent::config_builder().tls_config(tls).build().into()
}

fn locate_claude_cli() -> Option<String> {
    for candidate in ["/opt/homebrew/bin/claude", "/usr/local/bin/claude"] {
        if std::path::Path::new(candidate).is_file() {
            return Some(candidate.to_string());
        }
    }
    let out = Command::new("which").arg("claude").output().ok()?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return Some(s);
        }
    }
    None
}

fn detect_gcloud_project() -> Option<String> {
    let out = Command::new("gcloud")
        .args(["config", "get-value", "project"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() || s == "(unset)" { None } else { Some(s) }
}

fn get_gcloud_token() -> Option<String> {
    for args in [
        ["auth", "application-default", "print-access-token"].as_slice(),
        ["auth", "print-access-token"].as_slice(),
    ] {
        if let Ok(out) = Command::new("gcloud").args(args).output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    return Some(s);
                }
            }
        }
    }
    None
}

fn extract_gemini_text(body: &Value) -> Result<String> {
    let parts = body["candidates"][0]["content"]["parts"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Gemini response missing candidates[0].content.parts: {}", body))?;
    for part in parts.iter().rev() {
        if part.get("thought").and_then(|v| v.as_bool()) == Some(true) {
            continue;
        }
        if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
            if !txt.trim().is_empty() {
                return Ok(txt.to_string());
            }
        }
    }
    bail!("No text part in Gemini response")
}

fn call_gemini_studio(
    api_key: &str,
    primary_model: &str,
    images: &[(String, String)],
    user_text: &str,
) -> Result<String> {
    let fallbacks = ["gemini-3-flash-preview", "gemini-2.5-flash", "gemini-3.1-pro-preview"];
    let mut cands = vec![primary_model.to_string()];
    for f in fallbacks {
        if f != primary_model {
            cands.push(f.to_string());
        }
    }
    let mut parts = Vec::with_capacity(images.len() * 2 + 1);
    for (caption, b64) in images {
        parts.push(json!({"text": caption}));
        parts.push(json!({"inline_data": {"mime_type": "image/png", "data": b64}}));
    }
    parts.push(json!({"text": user_text}));

    let mut last_err = String::new();
    for m in cands {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
        );
        let payload = json!({
            "system_instruction": {"parts": [{"text": KITCHEN_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 8192,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 1024}
            }
        });
        match http_agent().post(&url).send_json(&payload) {
            Ok(mut resp) => {
                let body: Value = resp.body_mut().read_json()?;
                return extract_gemini_text(&body);
            }
            Err(e) => {
                last_err = format!("model={m}: {e}");
                let es = e.to_string();
                if es.contains("404") || es.contains("429") || es.contains("503") {
                    continue;
                }
                break;
            }
        }
    }
    bail!("Gemini API failed ({last_err})")
}

fn call_vertex_gemini(
    project: &str,
    location: &str,
    api_key: Option<&str>,
    primary_model: &str,
    images: &[(String, String)],
    user_text: &str,
) -> Result<String> {
    let token = get_gcloud_token();
    let mut parts = Vec::with_capacity(images.len() * 2 + 1);
    for (caption, b64) in images {
        parts.push(json!({"text": caption}));
        parts.push(json!({"inlineData": {"mimeType": "image/png", "data": b64}}));
    }
    parts.push(json!({"text": user_text}));

    let payload = json!({
        "systemInstruction": {"parts": [{"text": KITCHEN_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 1024}
        }
    });

    let fallbacks = ["gemini-3-flash-preview", "gemini-2.5-flash", "gemini-3.1-pro-preview"];
    let mut cands = vec![primary_model.to_string()];
    for f in fallbacks {
        if f != primary_model {
            cands.push(f.to_string());
        }
    }

    let mut last_err = String::new();
    for m in cands {
        let res = if let Some(tok) = &token {
            let host = if location == "global" {
                "aiplatform.googleapis.com".to_string()
            } else {
                format!("{location}-aiplatform.googleapis.com")
            };
            let url = format!(
                "https://{host}/v1beta1/projects/{project}/locations/{location}/publishers/google/models/{m}:generateContent"
            );
            http_agent()
                .post(&url)
                .header("Authorization", &format!("Bearer {tok}"))
                .header("x-goog-user-project", project)
                .send_json(&payload)
        } else if let Some(key) = api_key {
            let url = format!(
                "https://aiplatform.googleapis.com/v1beta1/publishers/google/models/{m}:generateContent?key={key}"
            );
            http_agent().post(&url).send_json(&payload)
        } else {
            bail!("Vertex AI requires gcloud ADC or VERTEX_API_KEY");
        };
        match res {
            Ok(mut resp) => {
                let body: Value = resp.body_mut().read_json()?;
                return extract_gemini_text(&body);
            }
            Err(e) => {
                last_err = format!("model={m}: {e}");
                let es = e.to_string();
                if es.contains("404") || es.contains("429") || es.contains("503") {
                    continue;
                }
                break;
            }
        }
    }
    bail!("Vertex Gemini API failed ({last_err})")
}

fn call_openai(
    api_key: &str,
    base_url: &str,
    model: &str,
    images: &[(String, String)],
    user_text: &str,
) -> Result<String> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let mut content = Vec::with_capacity(images.len() * 2 + 1);
    for (caption, b64) in images {
        content.push(json!({"type": "text", "text": caption}));
        content.push(json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}}));
    }
    content.push(json!({"type": "text", "text": user_text}));

    let payload = json!({
        "model": model,
        "temperature": 0.1,
        "max_tokens": 1400,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": KITCHEN_SYSTEM_PROMPT},
            {"role": "user", "content": content}
        ]
    });
    let mut resp = http_agent()
        .post(&url)
        .header("Authorization", &format!("Bearer {api_key}"))
        .send_json(&payload)?;
    let body: Value = resp.body_mut().read_json()?;
    body["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("OpenAI response missing content"))
}

fn build_anthropic_content(images: &[(String, String)], user_text: &str) -> Vec<Value> {
    let mut content = Vec::with_capacity(images.len() * 2 + 1);
    for (caption, b64) in images {
        content.push(json!({"type": "text", "text": caption}));
        content.push(json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}));
    }
    content.push(json!({"type": "text", "text": user_text}));
    content
}

fn call_anthropic(
    api_key: &str,
    primary_model: &str,
    images: &[(String, String)],
    user_text: &str,
) -> Result<String> {
    let content = build_anthropic_content(images, user_text);
    let fallbacks = ["claude-sonnet-4-6", "claude-3-7-sonnet-latest"];
    let mut cands = vec![primary_model.to_string()];
    for f in fallbacks {
        if f != primary_model {
            cands.push(f.to_string());
        }
    }
    let mut last_err = String::new();
    for m in cands {
        let payload = json!({
            "model": m,
            "max_tokens": 1400,
            "temperature": 0.1,
            "system": KITCHEN_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": content}]
        });
        match http_agent()
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .send_json(&payload)
        {
            Ok(mut resp) => {
                let body: Value = resp.body_mut().read_json()?;
                return body["content"][0]["text"]
                    .as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| anyhow::anyhow!("Anthropic response missing text"));
            }
            Err(e) => {
                last_err = format!("model={m}: {e}");
                if e.to_string().contains("404") || e.to_string().contains("529") {
                    continue;
                }
                break;
            }
        }
    }
    bail!("Anthropic Messages API failed ({last_err})")
}

/// Official headless Claude Code CLI multimodal adapter (`--input-format stream-json --output-format stream-json`).
fn call_claude_cli(
    bin_path: &str,
    model: &str,
    oauth_token: Option<&str>,
    images: &[(String, String)],
    user_text: &str,
) -> Result<String> {
    let content = build_anthropic_content(images, user_text);
    let stdin_line = serde_json::to_string(&json!({
        "type": "user",
        "message": {
            "role": "user",
            "content": content
        }
    }))?;

    let mut cmd = Command::new(bin_path);
    cmd.args([
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
        "--tools",
        "",
        "--disable-slash-commands",
        "--system-prompt",
        KITCHEN_SYSTEM_PROMPT,
        "--model",
        model,
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    // Ensure OAuth subscription tokens use the documented CLAUDE_CODE_OAUTH_TOKEN env var
    // instead of leaking into ANTHROPIC_API_KEY.
    if let Some(tok) = oauth_token {
        cmd.env_remove("ANTHROPIC_API_KEY");
        cmd.env("CLAUDE_CODE_OAUTH_TOKEN", tok);
    }

    let mut child = cmd.spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(stdin_line.as_bytes())?;
        stdin.write_all(b"\n")?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "claude CLI failed (code {:?}): {} {}",
            output.status.code(),
            stderr.trim(),
            &stdout[..stdout.len().min(300)]
        );
    }

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    extract_claude_cli_stream_text(&stdout_str)
}

pub fn extract_claude_cli_stream_text(stream_jsonl: &str) -> Result<String> {
    let mut final_result: Option<String> = None;
    let mut assistant_chunks = String::new();
    for line in stream_jsonl.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(l) {
            if v.get("type").and_then(|t| t.as_str()) == Some("result") {
                if let Some(r) = v.get("result").and_then(|s| s.as_str()) {
                    if !r.trim().is_empty() {
                        final_result = Some(r.to_string());
                    }
                }
            } else if v.get("type").and_then(|t| t.as_str()) == Some("assistant") {
                if let Some(arr) = v["message"]["content"].as_array() {
                    for blk in arr {
                        if let Some(txt) = blk.get("text").and_then(|s| s.as_str()) {
                            assistant_chunks.push_str(txt);
                        }
                    }
                }
            }
        }
    }
    if let Some(res) = final_result {
        return Ok(res);
    }
    if !assistant_chunks.trim().is_empty() {
        return Ok(assistant_chunks);
    }
    Ok(stream_jsonl.to_string())
}

fn hoist_top_level_params(val: &Value, dec: &mut VlmDecision) {
    for key in [
        "invert",
        "flip",
        "upside_down",
        "use_free_slot",
        "upright_lock",
        "touchdown_force",
        "release_on_place",
        "max_grip_force",
        "distance",
        "max_force",
        "release_at_end",
        "hinge_axis",
        "sweep_angle_rad",
        "radius_hint_m",
        "angle_rad",
        "from_arm",
        "to_arm",
        "handoff_xyz",
        "item_target_id",
        "item_box_yxyx",
        "door_angle_rad",
        "door_radius_m",
        "left_target_id",
        "right_target_id",
        "left_box_yxyx",
        "right_box_yxyx",
        "cloth_name",
        "target_name",
        "presses",
        "zone",
        "concurrent",
        "dock_after",
        "dest_id",
        "dest_box_yxyx",
        "handoff_id",
        "handoff_box_yxyx",
    ] {
        if let Some(v) = val.get(key) {
            if !v.is_null() && !dec.params.contains_key(key) {
                dec.params.insert(key.to_string(), v.clone());
            }
        }
    }
    if dec.params.get("flip").and_then(|v| v.as_bool()) == Some(true)
        || dec.params.get("upside_down").and_then(|v| v.as_bool()) == Some(true)
    {
        dec.params.insert("invert".into(), Value::Bool(true));
    }
    if let (Some(lv), Some(la)) = (val.get("left_action"), dec.left_action.as_mut()) {
        hoist_top_level_params(lv, la);
    }
    if let (Some(rv), Some(ra)) = (val.get("right_action"), dec.right_action.as_mut()) {
        hoist_top_level_params(rv, ra);
    }
}

pub fn parse_decision_json(raw: &str) -> Result<VlmDecision> {
    let trimmed = raw.trim();
    let start = trimmed
        .find('{')
        .ok_or_else(|| anyhow::anyhow!("VLM output missing JSON object: {}", &trimmed[..trimmed.len().min(200)]))?;
    // Stream-parse the first balanced JSON object (robust against multi-object outputs or trailing notes!)
    let mut stream = serde_json::Deserializer::from_str(&trimmed[start..]).into_iter::<Value>();
    let val = stream
        .next()
        .ok_or_else(|| anyhow::anyhow!("VLM JSON stream empty"))??;
    let mut dec: VlmDecision = serde_json::from_value(val.clone())?;
    hoist_top_level_params(&val, &mut dec);
    Ok(dec)
}
