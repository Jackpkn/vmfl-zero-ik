#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>

#define MAX_ARMS 4
#define MAX_LINK_BODIES 11
#define GEOM_NAME_LEN 48

static const char* PANDA_LINKS[MAX_LINK_BODIES] = {
    "link0", "link1", "link2", "link3", "link4",
    "link5", "link6", "link7", "hand", "left_finger", "right_finger"
};

typedef struct {
    double pos[4]; // x, y, yaw, lift
    double vel[4]; // vx, vy, vyaw, vlift
} MjMobileBaseState;

typedef struct {
    int present;
    int qpos_adr[4];
    int dof_adr[4];
    int act_id[4];
    double hold_pos[4];
} MjMobileBaseIds;

typedef struct {
    double q[7];
    double qdot[7];
    double finger_width_m;
    double timestamp_s;
    double ee_pos[3];
    double ee_mat[9];
    double jp[21];       // 3 x 7 row-major
    double jr[21];       // 3 x 7 row-major
    double mass_m[49];   // 7 x 7 row-major
    double h_bias[7];
    double link_pos[MAX_LINK_BODIES * 3];
} MjProprio;

typedef struct {
    float pos[3];
    float mat[9];        // row-major 3x3
    float size[3];
    float rgba[4];
    int32_t geom_type;
    int32_t dataid;
    int32_t group;
    int32_t body_id;
    char name[GEOM_NAME_LEN];
} MjGeomSnapshot;

typedef struct {
    int present;
    int ee_site_id;
    int arm_qpos_adr[7];
    int arm_dof_adr[7];
    int arm_act_id[7];
    int grip_act_id;
    int finger_qpos_adr[2];
    int finger_dof_adr[2];
    int link_body_ids[MAX_LINK_BODIES];
} MjArmIds;

typedef struct {
    mjModel* m;
    mjData* d;
    mjData* dyn_d;       // Robot-only shadow dynamics (zero external object leakage)
    int num_arms;
    MjArmIds arms[MAX_ARMS];
    MjMobileBaseIds valet_base;
    double valet_hold_q[2][7];
    double* jacp_buf;
    double* jacr_buf;
    double* full_m_buf;
} MjShim;

static void resolve_arm_ids(const mjModel* m, const char* prefix, MjArmIds* out) {
    memset(out, 0, sizeof(*out));
    char buf[64];

    snprintf(buf, sizeof(buf), "%sjoint1", prefix);
    if (mj_name2id(m, mjOBJ_JOINT, buf) < 0) {
        out->present = 0;
        return;
    }
    out->present = 1;

    snprintf(buf, sizeof(buf), "%see_tip", prefix);
    out->ee_site_id = mj_name2id(m, mjOBJ_SITE, buf);

    for (int i = 0; i < 7; ++i) {
        snprintf(buf, sizeof(buf), "%sjoint%d", prefix, i + 1);
        int jid = mj_name2id(m, mjOBJ_JOINT, buf);
        out->arm_qpos_adr[i] = (jid >= 0) ? m->jnt_qposadr[jid] : i;
        out->arm_dof_adr[i] = (jid >= 0) ? m->jnt_dofadr[jid] : i;

        snprintf(buf, sizeof(buf), "%stau%d", prefix, i + 1);
        out->arm_act_id[i] = mj_name2id(m, mjOBJ_ACTUATOR, buf);
    }

    snprintf(buf, sizeof(buf), "%sgripper_act", prefix);
    out->grip_act_id = mj_name2id(m, mjOBJ_ACTUATOR, buf);

    for (int f = 0; f < 2; ++f) {
        snprintf(buf, sizeof(buf), "%sfinger_joint%d", prefix, f + 1);
        int jid = mj_name2id(m, mjOBJ_JOINT, buf);
        out->finger_qpos_adr[f] = (jid >= 0) ? m->jnt_qposadr[jid] : (7 + f);
        out->finger_dof_adr[f] = (jid >= 0) ? m->jnt_dofadr[jid] : (7 + f);
    }

    for (int i = 0; i < MAX_LINK_BODIES; ++i) {
        snprintf(buf, sizeof(buf), "%s%s", prefix, PANDA_LINKS[i]);
        out->link_body_ids[i] = mj_name2id(m, mjOBJ_BODY, buf);
    }
}

static void init_valet_base(MjShim* s) {
    memset(&s->valet_base, 0, sizeof(s->valet_base));
    static const char* JNAMES[4] = { "valet_x", "valet_y", "valet_yaw", "valet_lift" };
    static const char* ANAMES[4] = { "valet_x_act", "valet_y_act", "valet_yaw_act", "valet_lift_act" };
    int all_ok = 1;
    for (int i = 0; i < 4; ++i) {
        int jid = mj_name2id(s->m, mjOBJ_JOINT, JNAMES[i]);
        int aid = mj_name2id(s->m, mjOBJ_ACTUATOR, ANAMES[i]);
        if (jid < 0 || aid < 0) {
            all_ok = 0;
            break;
        }
        s->valet_base.qpos_adr[i] = s->m->jnt_qposadr[jid];
        s->valet_base.dof_adr[i] = s->m->jnt_dofadr[jid];
        s->valet_base.act_id[i] = aid;
    }
    s->valet_base.present = all_ok;
    // Default home park pose in central studio corridor
    s->valet_base.hold_pos[0] = -0.95;
    s->valet_base.hold_pos[1] = -0.18;
    s->valet_base.hold_pos[2] = 0.0;
    s->valet_base.hold_pos[3] = 0.08;
}

static void init_all_arms(MjShim* s) {
    resolve_arm_ids(s->m, "left_", &s->arms[0]);
    resolve_arm_ids(s->m, "right_", &s->arms[1]);
    resolve_arm_ids(s->m, "mob_left_", &s->arms[2]);
    resolve_arm_ids(s->m, "mob_right_", &s->arms[3]);
    init_valet_base(s);

    int count = 0;
    for (int i = 0; i < MAX_ARMS; ++i) {
        if (s->arms[i].present) count++;
    }
    if (count == 0) {
        resolve_arm_ids(s->m, "", &s->arms[0]);
        count = s->arms[0].present ? 1 : 0;
    }
    s->num_arms = count;

    static const double DEF_L[7] = { 0.50, -0.46, 0.0, -2.35, 0.0, 1.90, 0.785 };
    static const double DEF_R[7] = { -0.50, -0.46, 0.0, -2.35, 0.0, 1.90, 0.785 };
    memcpy(s->valet_hold_q[0], DEF_L, sizeof(DEF_L));
    memcpy(s->valet_hold_q[1], DEF_R, sizeof(DEF_R));
}

MjShim* mj_shim_load_xml(const char* xml_path, char* err_buf, int err_len) {
    mjModel* m = mj_loadXML(xml_path, NULL, err_buf, err_len);
    if (!m) return NULL;
    MjShim* s = (MjShim*)calloc(1, sizeof(MjShim));
    if (!s) {
        mj_deleteModel(m);
        return NULL;
    }
    s->m = m;
    s->d = mj_makeData(m);
    s->dyn_d = mj_makeData(m);
    mj_resetData(m, s->dyn_d);
    s->jacp_buf = (double*)calloc((size_t)(3 * m->nv), sizeof(double));
    s->jacr_buf = (double*)calloc((size_t)(3 * m->nv), sizeof(double));
    s->full_m_buf = (double*)calloc((size_t)(m->nv * m->nv), sizeof(double));
    init_all_arms(s);
    mj_forward(s->m, s->d);
    return s;
}

void mj_shim_free(MjShim* s) {
    if (!s) return;
    free(s->jacp_buf);
    free(s->jacr_buf);
    free(s->full_m_buf);
    if (s->dyn_d) mj_deleteData(s->dyn_d);
    if (s->d) mj_deleteData(s->d);
    if (s->m) mj_deleteModel(s->m);
    free(s);
}

double mj_shim_timestep(const MjShim* s) {
    return s ? s->m->opt.timestep : 0.002;
}

int mj_shim_num_arms(const MjShim* s) {
    return s ? s->num_arms : 0;
}

static void apply_arm_ctrl(MjShim* s, int arm_idx, const double* tau7, double grip_half_m) {
    if (arm_idx < 0 || arm_idx >= MAX_ARMS || !s->arms[arm_idx].present) return;
    const MjArmIds* a = &s->arms[arm_idx];
    if (tau7) {
        for (int i = 0; i < 7; ++i) {
            int aid = a->arm_act_id[i];
            if (aid >= 0 && aid < s->m->nu) {
                s->d->ctrl[aid] = tau7[i];
            }
        }
    }
    if (a->grip_act_id >= 0 && a->grip_act_id < s->m->nu) {
        double g = grip_half_m;
        if (g < 0.0) g = 0.0;
        if (g > 0.04) g = 0.04;
        s->d->ctrl[a->grip_act_id] = g;
    }
}

static void apply_valet_base_ctrl(MjShim* s, const double* base_cmd4) {
    if (!s->valet_base.present || !base_cmd4) return;
    for (int i = 0; i < 4; ++i) {
        int aid = s->valet_base.act_id[i];
        if (aid >= 0 && aid < s->m->nu) {
            double cmd = base_cmd4[i];
            // Exact gravity-sag feedforward on the telescoping torso ball-screw lift (kp = 24000)!
            if (i == 3) {
                int dof = s->valet_base.dof_adr[3];
                cmd += s->d->qfrc_bias[dof] / 24000.0;
            }
            s->d->ctrl[aid] = cmd;
            s->valet_base.hold_pos[i] = base_cmd4[i];
        }
    }
}

void mj_shim_reset_household(MjShim* s, const double* q_left, const double* q_right,
                             const double* q_mob_left, const double* q_mob_right,
                             const double* valet_base4, int settle_steps) {
    if (!s) return;
    mj_resetData(s->m, s->d);
    const double* q_in[4] = {
        q_left,
        q_right,
        q_mob_left ? q_mob_left : q_left,
        q_mob_right ? q_mob_right : q_right
    };
    if (q_in[2]) memcpy(s->valet_hold_q[0], q_in[2], 7 * sizeof(double));
    if (q_in[3]) memcpy(s->valet_hold_q[1], q_in[3], 7 * sizeof(double));

    if (s->valet_base.present) {
        const double def_base[4] = { -0.95, -0.18, 0.0, 0.08 };
        const double* b = valet_base4 ? valet_base4 : def_base;
        for (int i = 0; i < 4; ++i) {
            s->d->qpos[s->valet_base.qpos_adr[i]] = b[i];
            s->d->qvel[s->valet_base.dof_adr[i]] = 0.0;
            s->valet_base.hold_pos[i] = b[i];
            s->d->ctrl[s->valet_base.act_id[i]] = b[i];
        }
    }

    for (int a_idx = 0; a_idx < MAX_ARMS; ++a_idx) {
        const MjArmIds* a = &s->arms[a_idx];
        if (!a->present) continue;
        if (q_in[a_idx]) {
            for (int i = 0; i < 7; ++i) {
                s->d->qpos[a->arm_qpos_adr[i]] = q_in[a_idx][i];
            }
        }
        s->d->qpos[a->finger_qpos_adr[0]] = 0.04;
        s->d->qpos[a->finger_qpos_adr[1]] = 0.04;
    }
    mj_forward(s->m, s->d);

    for (int k = 0; k < settle_steps; ++k) {
        if (s->valet_base.present) {
            apply_valet_base_ctrl(s, s->valet_base.hold_pos);
        }
        for (int a_idx = 0; a_idx < MAX_ARMS; ++a_idx) {
            const MjArmIds* a = &s->arms[a_idx];
            if (!a->present) continue;
            double tau[7];
            for (int i = 0; i < 7; ++i) {
                int qp = a->arm_qpos_adr[i];
                int qv = a->arm_dof_adr[i];
                double q_tgt = q_in[a_idx] ? q_in[a_idx][i] : s->m->qpos0[qp];
                double t = s->d->qfrc_bias[qv] + 120.0 * (q_tgt - s->d->qpos[qp]) - 20.0 * s->d->qvel[qv];
                if (t > 87.0) t = 87.0;
                if (t < -87.0) t = -87.0;
                tau[i] = t;
            }
            apply_arm_ctrl(s, a_idx, tau, 0.04);
        }
        mj_step(s->m, s->d);
    }
    mj_forward(s->m, s->d);
}

void mj_shim_reset_dual(MjShim* s, const double* q_left, const double* q_right, int settle_steps) {
    mj_shim_reset_household(s, q_left, q_right, q_left, q_right, NULL, settle_steps);
}

void mj_shim_step_dual(MjShim* s, const double* tau_left, double grip_left,
                       const double* tau_right, double grip_right) {
    if (!s) return;
    apply_arm_ctrl(s, 0, tau_left, grip_left);
    apply_arm_ctrl(s, 1, tau_right, grip_right);
    // Keep Valet stably parked in the apartment when stepping Chef only
    if (s->valet_base.present) {
        apply_valet_base_ctrl(s, s->valet_base.hold_pos);
    }
    for (int a_idx = 2; a_idx < MAX_ARMS; ++a_idx) {
        const MjArmIds* a = &s->arms[a_idx];
        if (!a->present) continue;
        double tau[7];
        for (int i = 0; i < 7; ++i) {
            int qp = a->arm_qpos_adr[i];
            int qv = a->arm_dof_adr[i];
            double q_tgt = s->valet_hold_q[a_idx - 2][i];
            double t = s->d->qfrc_bias[qv] + 95.0 * (q_tgt - s->d->qpos[qp]) - 18.0 * s->d->qvel[qv];
            if (t > 87.0) t = 87.0;
            if (t < -87.0) t = -87.0;
            tau[i] = t;
        }
        apply_arm_ctrl(s, a_idx, tau, 0.04);
    }
    mj_step(s->m, s->d);
}

void mj_shim_step_household(MjShim* s,
                            const double* tau_left, double grip_left,
                            const double* tau_right, double grip_right,
                            const double* tau_mob_left, double grip_mob_left,
                            const double* tau_mob_right, double grip_mob_right,
                            const double* valet_base_cmd4) {
    if (!s) return;
    apply_arm_ctrl(s, 0, tau_left, grip_left);
    apply_arm_ctrl(s, 1, tau_right, grip_right);
    apply_arm_ctrl(s, 2, tau_mob_left, grip_mob_left);
    apply_arm_ctrl(s, 3, tau_mob_right, grip_mob_right);
    apply_valet_base_ctrl(s, valet_base_cmd4);
    mj_step(s->m, s->d);
}

static void extract_arm_from_dyn(MjShim* s, int arm_idx, MjProprio* out, int include_dyn) {
    const MjArmIds* a = &s->arms[arm_idx];
    if (!a->present) return;

    for (int i = 0; i < 7; ++i) {
        out->q[i] = s->dyn_d->qpos[a->arm_qpos_adr[i]];
        out->qdot[i] = s->dyn_d->qvel[a->arm_dof_adr[i]];
    }
    double fw = s->d->qpos[a->finger_qpos_adr[0]] + s->d->qpos[a->finger_qpos_adr[1]];
    out->finger_width_m = (fw > 0.0) ? fw : 0.0;
    out->timestamp_s = s->d->time;

    if (a->ee_site_id >= 0) {
        memcpy(out->ee_pos, s->dyn_d->site_xpos + 3 * a->ee_site_id, 3 * sizeof(double));
        memcpy(out->ee_mat, s->dyn_d->site_xmat + 9 * a->ee_site_id, 9 * sizeof(double));
        mj_jacSite(s->m, s->dyn_d, s->jacp_buf, s->jacr_buf, a->ee_site_id);
        int nv = s->m->nv;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 7; ++c) {
                int dof = a->arm_dof_adr[c];
                out->jp[r * 7 + c] = s->jacp_buf[r * nv + dof];
                out->jr[r * 7 + c] = s->jacr_buf[r * nv + dof];
            }
        }
    }
    if (include_dyn) {
        int nv = s->m->nv;
        for (int r = 0; r < 7; ++r) {
            int dr = a->arm_dof_adr[r];
            out->h_bias[r] = s->dyn_d->qfrc_bias[dr];
            for (int c = 0; c < 7; ++c) {
                int dc = a->arm_dof_adr[c];
                out->mass_m[r * 7 + c] = s->full_m_buf[dr * nv + dc];
            }
        }
    }
    for (int i = 0; i < MAX_LINK_BODIES; ++i) {
        int bid = a->link_body_ids[i];
        if (bid >= 0) {
            memcpy(out->link_pos + 3 * i, s->dyn_d->xpos + 3 * bid, 3 * sizeof(double));
        } else {
            out->link_pos[3 * i + 0] = 0.0;
            out->link_pos[3 * i + 1] = 0.0;
            out->link_pos[3 * i + 2] = 0.0;
        }
    }
}

static void sync_arm_into_dyn(MjShim* s, int arm_idx) {
    const MjArmIds* a = &s->arms[arm_idx];
    if (!a->present) return;
    for (int i = 0; i < 7; ++i) {
        s->dyn_d->qpos[a->arm_qpos_adr[i]] = s->d->qpos[a->arm_qpos_adr[i]];
        s->dyn_d->qvel[a->arm_dof_adr[i]] = s->d->qvel[a->arm_dof_adr[i]];
    }
    s->dyn_d->qpos[a->finger_qpos_adr[0]] = s->d->qpos[a->finger_qpos_adr[0]];
    s->dyn_d->qpos[a->finger_qpos_adr[1]] = s->d->qpos[a->finger_qpos_adr[1]];
    s->dyn_d->qvel[a->finger_dof_adr[0]] = 0.0;
    s->dyn_d->qvel[a->finger_dof_adr[1]] = 0.0;
}

static void sync_valet_base_into_dyn(MjShim* s) {
    if (!s->valet_base.present) return;
    for (int i = 0; i < 4; ++i) {
        s->dyn_d->qpos[s->valet_base.qpos_adr[i]] = s->d->qpos[s->valet_base.qpos_adr[i]];
        s->dyn_d->qvel[s->valet_base.dof_adr[i]] = s->d->qvel[s->valet_base.dof_adr[i]];
    }
}

/// Computes robot-only kinematics + M(q) + h(q,qdot) for ALL 4 arms + Valet mobile base in one pass!
void mj_shim_get_household_proprio(MjShim* s, MjProprio* arms_out4, MjMobileBaseState* base_out) {
    if (!s) return;
    sync_valet_base_into_dyn(s);
    for (int i = 0; i < MAX_ARMS; ++i) {
        sync_arm_into_dyn(s, i);
    }

    mj_kinematics(s->m, s->dyn_d);
    mj_comPos(s->m, s->dyn_d);
    mj_crb(s->m, s->dyn_d);
    mj_comVel(s->m, s->dyn_d);
    mj_rne(s->m, s->dyn_d, 0, s->dyn_d->qfrc_bias);
    mj_fullM(s->m, s->dyn_d, s->full_m_buf);

    if (arms_out4) {
        for (int i = 0; i < MAX_ARMS; ++i) {
            if (s->arms[i].present) {
                extract_arm_from_dyn(s, i, &arms_out4[i], 1);
            }
        }
    }
    if (base_out && s->valet_base.present) {
        for (int i = 0; i < 4; ++i) {
            base_out->pos[i] = s->d->qpos[s->valet_base.qpos_adr[i]];
            base_out->vel[i] = s->d->qvel[s->valet_base.dof_adr[i]];
        }
    }
}

/// Computes robot-only kinematics + M(q) + h(q,qdot) for BOTH kitchen arms in a single pass.
void mj_shim_get_dual_proprio(MjShim* s, MjProprio* left_out, MjProprio* right_out) {
    if (!s) return;
    sync_valet_base_into_dyn(s);
    sync_arm_into_dyn(s, 0);
    sync_arm_into_dyn(s, 1);

    mj_kinematics(s->m, s->dyn_d);
    mj_comPos(s->m, s->dyn_d);
    mj_crb(s->m, s->dyn_d);
    mj_comVel(s->m, s->dyn_d);
    mj_rne(s->m, s->dyn_d, 0, s->dyn_d->qfrc_bias);
    mj_fullM(s->m, s->dyn_d, s->full_m_buf);

    if (left_out && s->arms[0].present) {
        extract_arm_from_dyn(s, 0, left_out, 1);
    }
    if (right_out && s->arms[1].present) {
        extract_arm_from_dyn(s, 1, right_out, 1);
    }
}

void mj_shim_compute_arm_kinematics(MjShim* s, int arm_idx, const double* q7,
                                    double* ee_pos, double* ee_mat,
                                    double* jp, double* jr,
                                    double* link_pos) {
    if (!s || !q7 || arm_idx < 0 || arm_idx >= MAX_ARMS || !s->arms[arm_idx].present) return;
    sync_valet_base_into_dyn(s);
    const MjArmIds* a = &s->arms[arm_idx];
    for (int i = 0; i < 7; ++i) {
        s->dyn_d->qpos[a->arm_qpos_adr[i]] = q7[i];
        s->dyn_d->qvel[a->arm_dof_adr[i]] = 0.0;
    }
    mj_kinematics(s->m, s->dyn_d);
    mj_comPos(s->m, s->dyn_d);

    if (ee_pos && a->ee_site_id >= 0) {
        memcpy(ee_pos, s->dyn_d->site_xpos + 3 * a->ee_site_id, 3 * sizeof(double));
    }
    if (ee_mat && a->ee_site_id >= 0) {
        memcpy(ee_mat, s->dyn_d->site_xmat + 9 * a->ee_site_id, 9 * sizeof(double));
    }
    if ((jp || jr) && a->ee_site_id >= 0) {
        mj_jacSite(s->m, s->dyn_d, s->jacp_buf, s->jacr_buf, a->ee_site_id);
        int nv = s->m->nv;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 7; ++c) {
                int dof = a->arm_dof_adr[c];
                if (jp) jp[r * 7 + c] = s->jacp_buf[r * nv + dof];
                if (jr) jr[r * 7 + c] = s->jacr_buf[r * nv + dof];
            }
        }
    }
    if (link_pos) {
        for (int i = 0; i < MAX_LINK_BODIES; ++i) {
            int bid = a->link_body_ids[i];
            if (bid >= 0) {
                memcpy(link_pos + 3 * i, s->dyn_d->xpos + 3 * bid, 3 * sizeof(double));
            } else {
                link_pos[3 * i + 0] = 0.0;
                link_pos[3 * i + 1] = 0.0;
                link_pos[3 * i + 2] = 0.0;
            }
        }
    }
}

int mj_shim_ngeom(const MjShim* s) {
    return s ? s->m->ngeom : 0;
}

int mj_shim_get_geoms(const MjShim* s, MjGeomSnapshot* out, int max_n) {
    if (!s || !out) return 0;
    int n = s->m->ngeom;
    if (n > max_n) n = max_n;
    for (int i = 0; i < n; ++i) {
        MjGeomSnapshot* g = &out[i];
        for (int k = 0; k < 3; ++k) {
            g->pos[k] = (float)s->d->geom_xpos[3 * i + k];
            g->size[k] = (float)s->m->geom_size[3 * i + k];
        }
        for (int k = 0; k < 9; ++k) {
            g->mat[k] = (float)s->d->geom_xmat[9 * i + k];
        }
        int matid = s->m->geom_matid[i];
        if (matid >= 0 && matid < s->m->nmat) {
            for (int k = 0; k < 4; ++k) {
                g->rgba[k] = s->m->mat_rgba[4 * matid + k];
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                g->rgba[k] = s->m->geom_rgba[4 * i + k];
            }
        }
        g->geom_type = s->m->geom_type[i];
        g->dataid = s->m->geom_dataid[i];
        g->group = s->m->geom_group[i];
        g->body_id = s->m->geom_bodyid[i];
        const char* nm = mj_id2name(s->m, mjOBJ_GEOM, i);
        if (nm) {
            strncpy(g->name, nm, GEOM_NAME_LEN - 1);
            g->name[GEOM_NAME_LEN - 1] = '\0';
        } else {
            g->name[0] = '\0';
        }
    }
    return n;
}

int mj_shim_nmesh(const MjShim* s) {
    return s ? s->m->nmesh : 0;
}

int mj_shim_mesh_face_count(const MjShim* s, int mesh_id) {
    if (!s || mesh_id < 0 || mesh_id >= s->m->nmesh) return 0;
    return s->m->mesh_facenum[mesh_id];
}

int mj_shim_extract_mesh_triangles(const MjShim* s, int mesh_id, float* out_buf, int max_faces) {
    if (!s || !out_buf || mesh_id < 0 || mesh_id >= s->m->nmesh) return 0;
    const mjModel* m = s->m;
    int v_adr = m->mesh_vertadr[mesh_id];
    int n_adr = m->mesh_normaladr[mesh_id];
    int n_num = m->mesh_normalnum[mesh_id];
    int f_adr = m->mesh_faceadr[mesh_id];
    int f_num = m->mesh_facenum[mesh_id];
    if (f_num > max_faces) f_num = max_faces;

    for (int f = 0; f < f_num; ++f) {
        int f_idx = f_adr + f;
        int vi0 = v_adr + m->mesh_face[3 * f_idx + 0];
        int vi1 = v_adr + m->mesh_face[3 * f_idx + 1];
        int vi2 = v_adr + m->mesh_face[3 * f_idx + 2];

        const float* p0 = &m->mesh_vert[3 * vi0];
        const float* p1 = &m->mesh_vert[3 * vi1];
        const float* p2 = &m->mesh_vert[3 * vi2];

        float e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
        float e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
        float fnx = e1y * e2z - e1z * e2y;
        float fny = e1z * e2x - e1x * e2z;
        float fnz = e1x * e2y - e1y * e2x;
        float fnl = sqrtf(fnx * fnx + fny * fny + fnz * fnz);
        if (fnl > 1e-8f) { fnx /= fnl; fny /= fnl; fnz /= fnl; }
        else { fnx = 0.0f; fny = 0.0f; fnz = 1.0f; }

        int has_nrm = (n_num > 0 && m->mesh_facenormal != NULL);
        const float* ps[3] = { p0, p1, p2 };
        for (int k = 0; k < 3; ++k) {
            float nx = fnx, ny = fny, nz = fnz;
            if (has_nrm) {
                int rel_n = m->mesh_facenormal[3 * f_idx + k];
                if (rel_n >= 0 && rel_n < n_num) {
                    const float* np = &m->mesh_normal[3 * (n_adr + rel_n)];
                    nx = np[0]; ny = np[1]; nz = np[2];
                }
            }
            float* dst = &out_buf[(f * 3 + k) * 6];
            dst[0] = ps[k][0]; dst[1] = ps[k][1]; dst[2] = ps[k][2];
            dst[3] = nx;       dst[4] = ny;       dst[5] = nz;
        }
    }
    return f_num;
}

int mj_shim_get_camera(const MjShim* s, const char* cam_name,
                       double* pos_out, double* mat_out, double* fovy_out) {
    if (!s || !cam_name) return 0;
    int cid = mj_name2id(s->m, mjOBJ_CAMERA, cam_name);
    if (cid < 0) return 0;
    if (pos_out) memcpy(pos_out, s->d->cam_xpos + 3 * cid, 3 * sizeof(double));
    if (mat_out) memcpy(mat_out, s->d->cam_xmat + 9 * cid, 9 * sizeof(double));
    if (fovy_out) *fovy_out = s->m->cam_fovy[cid];
    return 1;
}

int mj_shim_get_body_pose(const MjShim* s, const char* body_name,
                          double* pos_out, double* mat_out) {
    if (!s || !body_name) return 0;
    int bid = mj_name2id(s->m, mjOBJ_BODY, body_name);
    if (bid < 0) return 0;
    if (pos_out) memcpy(pos_out, s->d->xpos + 3 * bid, 3 * sizeof(double));
    if (mat_out) memcpy(mat_out, s->d->xmat + 9 * bid, 9 * sizeof(double));
    return 1;
}

int mj_shim_get_joint_qpos(const MjShim* s, const char* joint_name, double* out_val) {
    if (!s || !joint_name || !out_val) return 0;
    int jid = mj_name2id(s->m, mjOBJ_JOINT, joint_name);
    if (jid < 0) return 0;
    int adr = s->m->jnt_qposadr[jid];
    *out_val = s->d->qpos[adr];
    return 1;
}
