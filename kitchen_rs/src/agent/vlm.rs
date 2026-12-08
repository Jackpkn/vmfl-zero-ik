//! Native Rust Multi-Provider VLM Client (Google AI Studio Gemini, Vertex AI Gemini, OpenAI, Anthropic).

use crate::perception::rgbd::SoMDetection;
use anyhow::{Result, bail};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::process::Command;

pub const KITCHEN_SYSTEM_PROMPT: &str = r#"You are a closed-loop robotic physical reasoning controller operating a 7-DoF Franka Panda in a full realistic kitchen.
You NEVER output millimeter coordinates — you choose a Set-of-Mark "target_id" (matching a numbered [1], [2], ... badge in Image 1) OR a tight 2D "box_yxyx": [ymin, xmin, ymax, xmax] in [0, 1000] image coordinates, plus an affordance_type, and onboard RGB-D depth synthesis computes exact 6-DoF grasp poses.

AVAILABLE PRIMITIVES:
1. "approach_and_grasp":
   Grasp an object or handle cleanly.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]),
             "affordance_type": "body_pinch"|"top_grasp"|"handle_pull"
   Optional: "direction": "+x"|"-x"|"+y"|"-y"|"-z", "params": {"max_grip_force": 45.0}
2. "guarded_transport_and_place":
   Lift held object, move collision-free, and place gently onto a target surface or inside a hollow cup/bowl.
   Set "params": {"invert": true} to cleanly flip the held cup/object 180 degrees upside down in clear air before placing.
   Set "params": {"use_free_slot": true} to place onto an onboard verified clear countertop spot.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax] OR "params": {"use_free_slot": true}),
             "affordance_type": "flat_surface"
   Optional: "params": {"upright_lock": true, "touchdown_force": 2.0, "release_on_place": true, "invert": false, "use_free_slot": false}
3. "constrained_slide":
   Pull or push a grasped sliding drawer handle along a world axis ("+x"|"-x"|"+y"|"-y").
   Required: "direction", "params": {"distance": 0.13, "max_force": 20.0, "release_at_end": true}
4. "constrained_hinge":
   Twist a grasped rotary stove knob ("radius_hint_m": 0.0, "hinge_axis": "+z", "sweep_angle_rad": 1.6 to turn ON or -1.6 to turn OFF)
   OR swing a grasped hinged cabinet door ("radius_hint_m": 0.11, "hinge_axis": "-z", "direction": "-y", "sweep_angle_rad": 1.2).
   NEVER use constrained_hinge to invert a free tabletop cup/object (use guarded_transport_and_place with "invert": true!).
5. "pivot_and_pour":
   Move held kettle or milk pitcher above a receiving cup and smoothly pour liquid into it!
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]) (target cup!),
             "params": {"angle_rad": 2.05}
6. "release_and_clear": Open gripper and retract arm to clear overhead view.
7. "DONE": Visually verified that EVERY part of the user's goal is complete in the CURRENT images.
8. "FAIL": Physically impossible.

TEA-MAKING PHYSICS:
- To boil water in the kettle: grasp the red-fin rotary stove knob (front-right beside the black induction cooktop) with "handle_pull" -> call "constrained_hinge" (radius_hint_m=0.0, hinge_axis="+z", sweep_angle_rad=1.6, release_at_end=true) so the burner glows orange-red and heats the kettle to 100 C!
- Drop the crimson tea bag and/or white sugar cube into the terracotta ceramic tea cup via approach_and_grasp -> guarded_transport_and_place.
- Pour hot water from the stainless-steel kettle (and milk from the white milk pitcher if requested) into the tea cup via approach_and_grasp -> pivot_and_pour -> guarded_transport_and_place (set vessel back down cleanly!).

Respond with STRICT JSON ONLY (no markdown fences):
{
  "reasoning": "<concise visual + physical reasoning>",
  "primitive": "<primitive name>",
  "target_id": <int> or null,
  "box_yxyx": [ymin, xmin, ymax, xmax] or null,
  "affordance_type": "body_pinch"|"top_grasp"|"handle_pull"|"flat_surface"|null,
  "direction": "+x"|"-x"|"+y"|"-y"|"+z"|"-z"|null,
  "params": {}
}"#;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VlmDecision {
    #[serde(default)]
    pub reasoning: String,
    pub primitive: String,
    #[serde(default)]
    pub target_id: Option<usize>,
    #[serde(default)]
    pub box_yxyx: Option<[f64; 4]>,
    #[serde(default)]
    pub affordance_type: Option<String>,
    #[serde(default)]
    pub direction: Option<String>,
    #[serde(default)]
    pub params: HashMap<String, Value>,
}

#[derive(Clone, Debug)]
pub enum VlmProvider {
    Gemini { api_key: String, model: String },
    Vertex { project: String, location: String, api_key: Option<String>, model: String },
    OpenAi { api_key: String, base_url: String, model: String },
    Anthropic { api_key: String, model: String },
}

impl VlmProvider {
    pub fn display_name(&self) -> String {
        match self {
            VlmProvider::Gemini { model, .. } => format!("gemini:{model}"),
            VlmProvider::Vertex { model, .. } => format!("vertex:{model}"),
            VlmProvider::OpenAi { model, .. } => format!("openai:{model}"),
            VlmProvider::Anthropic { model, .. } => format!("anthropic:{model}"),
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
            let model = model_override
                .clone()
                .or_else(|| env_opt(&["GEMINI_MODEL"]))
                .unwrap_or_else(|| "gemini-3.8-flash".into());
            Some(VlmProvider::Gemini { api_key: key, model })
        };
        let try_vertex = || -> Option<Self> {
            let api_key = env_opt(&["VERTEX_API_KEY", "GOOGLE_CLOUD_API_KEY"]);
            let proj = env_opt(&["GOOGLE_CLOUD_PROJECT", "VERTEX_PROJECT", "GCLOUD_PROJECT"])
                .or_else(detect_gcloud_project);
            if api_key.is_none() && proj.is_none() {
                return None;
            }
            let model = model_override
                .clone()
                .or_else(|| env_opt(&["VERTEX_MODEL", "GEMINI_MODEL"]))
                .unwrap_or_else(|| "gemini-4-argon".into());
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
        let try_anthropic = || -> Option<Self> {
            let key = env_opt(&["ANTHROPIC_API_KEY"])?;
            let model = model_override
                .clone()
                .or_else(|| env_opt(&["ANTHROPIC_MODEL"]))
                .unwrap_or_else(|| "claude-sonnet-4-6".into());
            Some(VlmProvider::Anthropic { api_key: key, model })
        };

        match m.as_str() {
            "gemini" => try_gemini().ok_or_else(|| anyhow::anyhow!("Set GEMINI_API_KEY in .env or environment for --backend gemini.")),
            "vertex" => try_vertex().ok_or_else(|| anyhow::anyhow!("Configure gcloud ADC + GOOGLE_CLOUD_PROJECT or VERTEX_API_KEY for --backend vertex.")),
            "openai" => try_openai().ok_or_else(|| anyhow::anyhow!("Set OPENAI_API_KEY for --backend openai.")),
            "anthropic" => try_anthropic().ok_or_else(|| anyhow::anyhow!("Set ANTHROPIC_API_KEY for --backend anthropic.")),
            "auto" => {
                try_gemini()
                    .or_else(try_vertex)
                    .or_else(try_anthropic)
                    .or_else(try_openai)
                    .ok_or_else(|| anyhow::anyhow!("No VLM API key found. Add GEMINI_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY) to .env, or run with --demo-tea!"))
            }
            other => bail!("Unknown VLM backend: {other}. Use auto|gemini|vertex|openai|anthropic."),
        }
    }

    pub fn decide_next_action(
        &self,
        overhead_png: &[u8],
        front_png: &[u8],
        task: &str,
        thermal_summary: &str,
        proprio_summary: &str,
        som_dets: &[SoMDetection],
        history: &[String],
    ) -> Result<VlmDecision> {
        let user_text = format!(
            "TASK: {task}\n\
             IMAGE AXES: In Image 1 (overhead), +X is down-screen (toward backsplash), +Y is right-screen (toward cabinets/sink), -Y is left-screen (toward induction stove).\n\
             KITCHEN STATE: {thermal_summary}\n\
             ROBOT PROPRIOCEPTION: {proprio_summary}\n\
             SET-OF-MARK DETECTIONS (Image 1): {}\n\
             RECENT HISTORY:\n{}\n\
             Output STRICT JSON for the single next action:",
            serde_json::to_string(som_dets)?,
            if history.is_empty() {
                "  (none yet)".to_string()
            } else {
                history.iter().rev().take(6).rev().cloned().collect::<Vec<_>>().join("\n")
            }
        );

        let b64_over = base64::engine::general_purpose::STANDARD.encode(overhead_png);
        let b64_front = base64::engine::general_purpose::STANDARD.encode(front_png);

        let raw = match self {
            VlmProvider::Gemini { api_key, model } => {
                call_gemini_studio(api_key, model, &b64_over, &b64_front, &user_text)?
            }
            VlmProvider::Vertex { project, location, api_key, model } => {
                call_vertex_gemini(project, location, api_key.as_deref(), model, &b64_over, &b64_front, &user_text)?
            }
            VlmProvider::OpenAi { api_key, base_url, model } => {
                call_openai(api_key, base_url, model, &b64_over, &b64_front, &user_text)?
            }
            VlmProvider::Anthropic { api_key, model } => {
                call_anthropic(api_key, model, &b64_over, &b64_front, &user_text)?
            }
        };
        parse_decision_json(&raw)
    }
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

fn call_gemini_studio(api_key: &str, primary_model: &str, b64_over: &str, b64_front: &str, user_text: &str) -> Result<String> {
    let fallbacks = ["gemini-4-argon", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview"];
    let mut cands = vec![primary_model.to_string()];
    for f in fallbacks {
        if f != primary_model {
            cands.push(f.to_string());
        }
    }
    let mut last_err = String::new();
    for m in cands {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
        );
        let payload = json!({
            "system_instruction": {"parts": [{"text": KITCHEN_SYSTEM_PROMPT}]},
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": "Image 1 (Calibrated Overhead Camera with [0..1000] grid & Set-of-Mark badges):"},
                    {"inline_data": {"mime_type": "image/png", "data": b64_over}},
                    {"text": "Image 2 (3/4 Perspective Kitchen View showing heights, stove glow, steam & drawers):"},
                    {"inline_data": {"mime_type": "image/png", "data": b64_front}},
                    {"text": user_text}
                ]
            }],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 4096,
                "responseMimeType": "application/json"
            }
        });
        match ureq::post(&url).send_json(&payload) {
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
    b64_over: &str,
    b64_front: &str,
    user_text: &str,
) -> Result<String> {
    let token = get_gcloud_token();
    let payload = json!({
        "systemInstruction": {"parts": [{"text": KITCHEN_SYSTEM_PROMPT}]},
        "contents": [{
            "role": "user",
            "parts": [
                {"text": "Image 1 (Overhead with [0..1000] grid & Set-of-Mark badges):"},
                {"inlineData": {"mimeType": "image/png", "data": b64_over}},
                {"text": "Image 2 (3/4 Perspective Kitchen View):"},
                {"inlineData": {"mimeType": "image/png", "data": b64_front}},
                {"text": user_text}
            ]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json"
        }
    });

    let mut resp = if let Some(tok) = token {
        let host = if location == "global" {
            "aiplatform.googleapis.com".to_string()
        } else {
            format!("{location}-aiplatform.googleapis.com")
        };
        let url = format!(
            "https://{host}/v1beta1/projects/{project}/locations/{location}/publishers/google/models/{primary_model}:generateContent"
        );
        ureq::post(&url)
            .header("Authorization", &format!("Bearer {tok}"))
            .header("x-goog-user-project", project)
            .send_json(&payload)?
    } else if let Some(key) = api_key {
        let url = format!(
            "https://aiplatform.googleapis.com/v1beta1/publishers/google/models/{primary_model}:generateContent?key={key}"
        );
        ureq::post(&url).send_json(&payload)?
    } else {
        bail!("Vertex AI requires gcloud ADC or VERTEX_API_KEY");
    };
    let body: Value = resp.body_mut().read_json()?;
    extract_gemini_text(&body)
}

fn call_openai(api_key: &str, base_url: &str, model: &str, b64_over: &str, b64_front: &str, user_text: &str) -> Result<String> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let payload = json!({
        "model": model,
        "temperature": 0.1,
        "max_tokens": 1200,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": KITCHEN_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": "Image 1 (Overhead):"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64_over}")}},
                {"type": "text", "text": "Image 2 (3/4 Kitchen View):"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64_front}")}},
                {"type": "text", "text": user_text}
            ]}
        ]
    });
    let mut resp = ureq::post(&url)
        .header("Authorization", &format!("Bearer {api_key}"))
        .send_json(&payload)?;
    let body: Value = resp.body_mut().read_json()?;
    body["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("OpenAI response missing content"))
}

fn call_anthropic(api_key: &str, model: &str, b64_over: &str, b64_front: &str, user_text: &str) -> Result<String> {
    let payload = json!({
        "model": model,
        "max_tokens": 1200,
        "temperature": 0.1,
        "system": KITCHEN_SYSTEM_PROMPT,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Image 1 (Overhead):"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_over}},
                {"type": "text", "text": "Image 2 (3/4 Kitchen View):"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_front}},
                {"type": "text", "text": user_text}
            ]
        }]
    });
    let mut resp = ureq::post("https://api.anthropic.com/v1/messages")
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .send_json(&payload)?;
    let body: Value = resp.body_mut().read_json()?;
    body["content"][0]["text"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("Anthropic response missing text"))
}

pub fn parse_decision_json(raw: &str) -> Result<VlmDecision> {
    let trimmed = raw.trim();
    let start = trimmed
        .find('{')
        .ok_or_else(|| anyhow::anyhow!("VLM output missing JSON object: {}", &trimmed[..trimmed.len().min(200)]))?;
    let end = trimmed
        .rfind('}')
        .ok_or_else(|| anyhow::anyhow!("VLM output missing closing brace"))?;
    let slice = &trimmed[start..=end];
    let val: Value = serde_json::from_str(slice)?;
    let mut dec: VlmDecision = serde_json::from_value(val.clone())?;
    // Hoist common top-level param aliases cleanly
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
    Ok(dec)
}
