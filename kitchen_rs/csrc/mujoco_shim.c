#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>

#define MAX_LINK_BODIES 11
#define GEOM_NAME_LEN 48

static const char* PANDA_LINKS[MAX_LINK_BODIES] = {
    "link0", "link1", "link2", "link3", "link4",
    "link5", "link6", "link7", "hand", "left_finger", "right_finger"
};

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
    mjModel* m;
    mjData* d;
    mjData* dyn_d;       // Robot-only shadow dynamics (zero external object leakage!)
    int ee_site_id;
    int arm_qpos_adr[7];
    int arm_dof_adr[7];
    int finger_qpos_adr[2];
    int finger_dof_adr[2];
    int link_body_ids[MAX_LINK_BODIES];
    double* jacp_buf;
    double* jacr_buf;
    double* full_m_buf;
} MjShim;

static void init_ids(MjShim* s) {
    s->ee_site_id = mj_name2id(s->m, mjOBJ_SITE, "ee_tip");
    if (s->ee_site_id < 0) {
        s->ee_site_id = mj_name2id(s->m, mjOBJ_SITE, "grip_site");
    }
    if (s->ee_site_id < 0 && s->m->nsite > 0) {
        s->ee_site_id = 0;
    }

    static const char* ARM_JOINTS[7] = {
        "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"
    };
    for (int i = 0; i < 7; ++i) {
        int jid = mj_name2id(s->m, mjOBJ_JOINT, ARM_JOINTS[i]);
        s->arm_qpos_adr[i] = (jid >= 0) ? s->m->jnt_qposadr[jid] : i;
        s->arm_dof_adr[i] = (jid >= 0) ? s->m->jnt_dofadr[jid] : i;
    }

    int j1 = mj_name2id(s->m, mjOBJ_JOINT, "finger_joint1");
    int j2 = mj_name2id(s->m, mjOBJ_JOINT, "finger_joint2");
    s->finger_qpos_adr[0] = (j1 >= 0) ? s->m->jnt_qposadr[j1] : 7;
    s->finger_qpos_adr[1] = (j2 >= 0) ? s->m->jnt_qposadr[j2] : 8;
    s->finger_dof_adr[0] = (j1 >= 0) ? s->m->jnt_dofadr[j1] : 7;
    s->finger_dof_adr[1] = (j2 >= 0) ? s->m->jnt_dofadr[j2] : 8;

    for (int i = 0; i < MAX_LINK_BODIES; ++i) {
        s->link_body_ids[i] = mj_name2id(s->m, mjOBJ_BODY, PANDA_LINKS[i]);
    }
}

MjShim* mj_shim_load_xml(const char* xml_path, char* err_buf, int err_len) {
    mjModel* m = mj_loadXML(xml_path, NULL, err_buf, err_len);
    if (!m) {
        return NULL;
    }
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
    init_ids(s);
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

void mj_shim_reset(MjShim* s, const double* q7, int settle_steps) {
    if (!s) return;
    mj_resetData(s->m, s->d);
    if (q7) {
        for (int i = 0; i < 7; ++i) {
            s->d->qpos[s->arm_qpos_adr[i]] = q7[i];
        }
    }
    s->d->qpos[s->finger_qpos_adr[0]] = 0.04;
    s->d->qpos[s->finger_qpos_adr[1]] = 0.04;
    mj_forward(s->m, s->d);

    for (int k = 0; k < settle_steps; ++k) {
        for (int i = 0; i < 7; ++i) {
            int qp = s->arm_qpos_adr[i];
            int qv = s->arm_dof_adr[i];
            double q_err = (q7 ? q7[i] : s->m->qpos0[qp]) - s->d->qpos[qp];
            double tau = s->d->qfrc_bias[qv] + 120.0 * q_err - 20.0 * s->d->qvel[qv];
            if (tau > 87.0) tau = 87.0;
            if (tau < -87.0) tau = -87.0;
            s->d->ctrl[i] = tau;
        }
        if (s->m->nu > 7) {
            s->d->ctrl[7] = 0.04; // full open (0.04m per finger on tendon split)
        }
        mj_step(s->m, s->d);
    }
    mj_forward(s->m, s->d);
}

void mj_shim_step(MjShim* s, const double* tau7, double grip_half_m) {
    if (!s || !tau7) return;
    for (int i = 0; i < 7 && i < s->m->nu; ++i) {
        s->d->ctrl[i] = tau7[i];
    }
    if (s->m->nu > 7) {
        double g = grip_half_m;
        if (g < 0.0) g = 0.0;
        if (g > 0.04) g = 0.04;
        // Panda tendon position actuator ctrlrange is [0.0, 0.04] m directly
        s->d->ctrl[7] = g;
    }
    mj_step(s->m, s->d);
}

static void fill_kinematics_from_dyn(MjShim* s, const double* q7, const double* qdot7,
                                     double* ee_pos, double* ee_mat,
                                     double* jp, double* jr,
                                     double* mass_m, double* h_bias,
                                     double* link_pos) {
    // Pure robot-only URDF kinematics & dynamics on isolated shadow mjData (zero collision/solver overhead!)
    for (int i = 0; i < 7; ++i) {
        s->dyn_d->qpos[s->arm_qpos_adr[i]] = q7[i];
        s->dyn_d->qvel[s->arm_dof_adr[i]] = qdot7 ? qdot7[i] : 0.0;
    }
    s->dyn_d->qpos[s->finger_qpos_adr[0]] = s->d->qpos[s->finger_qpos_adr[0]];
    s->dyn_d->qpos[s->finger_qpos_adr[1]] = s->d->qpos[s->finger_qpos_adr[1]];
    s->dyn_d->qvel[s->finger_dof_adr[0]] = 0.0;
    s->dyn_d->qvel[s->finger_dof_adr[1]] = 0.0;

    mj_kinematics(s->m, s->dyn_d);
    mj_comPos(s->m, s->dyn_d);
    if (mass_m) {
        mj_crb(s->m, s->dyn_d);
    }
    if (h_bias) {
        mj_comVel(s->m, s->dyn_d);
        mj_rne(s->m, s->dyn_d, 0, s->dyn_d->qfrc_bias);
    }

    if (ee_pos && s->ee_site_id >= 0) {
        memcpy(ee_pos, s->dyn_d->site_xpos + 3 * s->ee_site_id, 3 * sizeof(double));
    }
    if (ee_mat && s->ee_site_id >= 0) {
        memcpy(ee_mat, s->dyn_d->site_xmat + 9 * s->ee_site_id, 9 * sizeof(double));
    }
    if ((jp || jr) && s->ee_site_id >= 0) {
        mj_jacSite(s->m, s->dyn_d, s->jacp_buf, s->jacr_buf, s->ee_site_id);
        int nv = s->m->nv;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 7; ++c) {
                int dof = s->arm_dof_adr[c];
                if (jp) jp[r * 7 + c] = s->jacp_buf[r * nv + dof];
                if (jr) jr[r * 7 + c] = s->jacr_buf[r * nv + dof];
            }
        }
    }
    if (mass_m) {
        mj_fullM(s->m, s->dyn_d, s->full_m_buf);
        int nv = s->m->nv;
        for (int r = 0; r < 7; ++r) {
            int dr = s->arm_dof_adr[r];
            for (int c = 0; c < 7; ++c) {
                int dc = s->arm_dof_adr[c];
                mass_m[r * 7 + c] = s->full_m_buf[dr * nv + dc];
            }
        }
    }
    if (h_bias) {
        for (int i = 0; i < 7; ++i) {
            h_bias[i] = s->dyn_d->qfrc_bias[s->arm_dof_adr[i]];
        }
    }
    if (link_pos) {
        for (int i = 0; i < MAX_LINK_BODIES; ++i) {
            int bid = s->link_body_ids[i];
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

void mj_shim_get_proprio(MjShim* s, MjProprio* out) {
    if (!s || !out) return;
    for (int i = 0; i < 7; ++i) {
        out->q[i] = s->d->qpos[s->arm_qpos_adr[i]];
        out->qdot[i] = s->d->qvel[s->arm_dof_adr[i]];
    }
    double fw = s->d->qpos[s->finger_qpos_adr[0]] + s->d->qpos[s->finger_qpos_adr[1]];
    out->finger_width_m = (fw > 0.0) ? fw : 0.0;
    out->timestamp_s = s->d->time;
    fill_kinematics_from_dyn(
        s, out->q, out->qdot,
        out->ee_pos, out->ee_mat,
        out->jp, out->jr,
        out->mass_m, out->h_bias,
        out->link_pos
    );
}

void mj_shim_compute_arm_kinematics(MjShim* s, const double* q7,
                                    double* ee_pos, double* ee_mat,
                                    double* jp, double* jr,
                                    double* link_pos) {
    if (!s || !q7) return;
    fill_kinematics_from_dyn(s, q7, NULL, ee_pos, ee_mat, jp, jr, NULL, NULL, link_pos);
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

// Writes 3 vertices * 6 floats (px, py, pz, nx, ny, nz) per triangle into out_buf.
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

        // Compute fallback face normal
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

int mj_shim_set_body_free_pos(MjShim* s, const char* joint_name, const double* xyz) {
    if (!s || !joint_name || !xyz) return 0;
    int jid = mj_name2id(s->m, mjOBJ_JOINT, joint_name);
    if (jid < 0) return 0;
    int adr = s->m->jnt_qposadr[jid];
    s->d->qpos[adr + 0] = xyz[0];
    s->d->qpos[adr + 1] = xyz[1];
    s->d->qpos[adr + 2] = xyz[2];
    mj_forward(s->m, s->d);
    return 1;
}
