//! Full Kitchen Architectural Backdrop & Calibrated Multi-Camera Rig.
//!
//! Creates a realistic 1.48 m wide residential kitchen counter with oak butcher-block slab,
//! dark slate lower cabinetry with brushed brass pulls, full-width ceramic subway-tile backsplash,
//! floating walnut wall shelf with ceramic spice jars & stacked porcelain plates,
//! brushed stainless range hood & chimney, and calibrated overhead/front cameras.

pub fn kitchen_architecture_xml() -> &'static str {
    r#"    <!-- Calibrated Multi-Camera Rig (rendered natively on Apple M4 Metal!) -->
    <camera name="overhead_cam" pos="0.68 0.00 1.46" mode="fixed" fovy="48" xyaxes="0 1 0 -0.990 0 0.141"/>
    <camera name="front_cam" pos="1.32 -0.35 0.66" mode="fixed" fovy="45" xyaxes="0.34 0.94 0.0 -0.40 0.14 0.90"/>

    <!-- =================== FULL REALISTIC 1.48m KITCHEN ARCHITECTURE =================== -->
    <!-- Physics contact plane at z=0 (rendered flush with butcher-block oak countertop slab) -->
    <geom name="table_top" type="plane" pos="0.40 0.0 0.0" size="2.4 2.4 0.05"
          rgba="0.72 0.56 0.39 1" friction="0.62 0.03 0.01" condim="4" contype="1" conaffinity="1" group="0"/>

    <!-- Thick 1.48m Butcher-Block Oak Countertop Slab -->
    <geom name="kitchen_counter_slab" type="box" pos="0.39 0.0 -0.025" size="0.54 0.76 0.024"
          rgba="0.68 0.50 0.33 1" contype="0" conaffinity="0" group="2"/>
    <!-- Dark Slate Lower Cabinetry + Recessed Panel Trim + Brushed Brass Drawer Pulls -->
    <geom name="kitchen_lower_cab" type="box" pos="0.41 0.0 -0.44" size="0.50 0.74 0.39"
          rgba="0.21 0.24 0.28 1" contype="0" conaffinity="0" group="2"/>
    <geom name="lower_cab_panel_l" type="box" pos="-0.095 0.44 -0.44" size="0.008 0.24 0.30"
          rgba="0.17 0.20 0.24 1" contype="0" conaffinity="0" group="2"/>
    <geom name="lower_cab_panel_c" type="box" pos="-0.095 0.00 -0.44" size="0.008 0.18 0.30"
          rgba="0.17 0.20 0.24 1" contype="0" conaffinity="0" group="2"/>
    <geom name="lower_cab_panel_r" type="box" pos="-0.095 -0.44 -0.44" size="0.008 0.24 0.30"
          rgba="0.17 0.20 0.24 1" contype="0" conaffinity="0" group="2"/>
    <geom name="lower_cab_handle_l" type="box" pos="-0.112 0.44 -0.20" size="0.006 0.065 0.007"
          rgba="0.88 0.70 0.26 1" contype="0" conaffinity="0" group="2"/>
    <geom name="lower_cab_handle_c" type="box" pos="-0.112 0.00 -0.20" size="0.006 0.065 0.007"
          rgba="0.88 0.70 0.26 1" contype="0" conaffinity="0" group="2"/>
    <geom name="lower_cab_handle_r" type="box" pos="-0.112 -0.44 -0.20" size="0.006 0.065 0.007"
          rgba="0.88 0.70 0.26 1" contype="0" conaffinity="0" group="2"/>

    <!-- Ceramic Tile Kitchen Floor -->
    <geom name="kitchen_floor" type="box" pos="0.30 0.0 -0.84" size="2.8 2.8 0.02"
          rgba="0.32 0.31 0.30 1" contype="0" conaffinity="0" group="2"/>

    <!-- Full-Width Warm Ceramic Subway-Tile Backsplash & Side Walls -->
    <geom name="kitchen_backsplash" type="box" pos="0.93 0.0 0.46" size="0.02 0.78 0.50"
          rgba="0.91 0.90 0.86 1" contype="0" conaffinity="0" group="2"/>
    <geom name="kitchen_side_wall_l" type="box" pos="0.41 0.78 0.46" size="0.54 0.02 0.50"
          rgba="0.86 0.85 0.81 1" contype="0" conaffinity="0" group="2"/>

    <!-- Floating Walnut Wall Shelf + Ceramic Spice Jars + Stacked Porcelain Dinner Plates -->
    <geom name="kitchen_shelf_wood" type="box" pos="0.84 0.16 0.48" size="0.090 0.48 0.015"
          rgba="0.54 0.36 0.21 1" contype="0" conaffinity="0" group="2"/>
    <geom name="decor_jar_1" type="cylinder" pos="0.83 -0.02 0.538" size="0.024 0.042"
          rgba="0.78 0.42 0.16 1" contype="0" conaffinity="0" group="2"/>
    <geom name="decor_jar_2" type="cylinder" pos="0.83 0.07 0.534" size="0.022 0.038"
          rgba="0.28 0.56 0.34 1" contype="0" conaffinity="0" group="2"/>
    <geom name="decor_jar_3" type="cylinder" pos="0.83 0.16 0.542" size="0.025 0.046"
          rgba="0.84 0.66 0.22 1" contype="0" conaffinity="0" group="2"/>
    <geom name="decor_plate_1" type="cylinder" pos="0.83 0.36 0.502" size="0.070 0.006"
          rgba="0.95 0.94 0.91 1" contype="0" conaffinity="0" group="2"/>
    <geom name="decor_plate_2" type="cylinder" pos="0.83 0.36 0.516" size="0.068 0.006"
          rgba="0.93 0.92 0.89 1" contype="0" conaffinity="0" group="2"/>
    <geom name="decor_plate_3" type="cylinder" pos="0.83 0.36 0.530" size="0.064 0.006"
          rgba="0.95 0.94 0.91 1" contype="0" conaffinity="0" group="2"/>

    <!-- Brushed Stainless Steel Range Hood & Chimney (centered over 2-burner induction stove!) -->
    <geom name="kitchen_hood_canopy" type="box" pos="0.76 -0.38 0.66" size="0.16 0.24 0.055"
          rgba="0.76 0.79 0.83 1" contype="0" conaffinity="0" group="2"/>
    <geom name="kitchen_hood_chimney" type="box" pos="0.83 -0.38 0.86" size="0.07 0.10 0.16"
          rgba="0.74 0.77 0.81 1" contype="0" conaffinity="0" group="2"/>
    <!-- Under-hood LED light strip -->
    <geom name="kitchen_hood_light" type="box" pos="0.74 -0.38 0.602" size="0.03 0.16 0.003"
          rgba="1.0 0.96 0.86 1" contype="0" conaffinity="0" group="2"/>"#
}
