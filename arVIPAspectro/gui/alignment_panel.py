"""
Alignment Panel (`AlignmentWidget`) for live optical alignment diagnostics.

Organized as collapsible sections (one per alignment tool).
First section: "Last lens alignment":
  1. Capture a Laser spectrum and a Rubidium absorption spectrum (or reuse existing session calibration).
  2. Calibrate the 2D frequency axis (Laser gnomonic geometry + Rb FSR).
  3. Launch the live "Wizard" to measure in real time the laser-line Half-Width at Half-Maximum (HWHM)
     across the detector on a vertically binned image (horizontal binning fixed at 1 for maximum
     frequency dispersion), displaying:
       - 2D spatial distribution of HWHM on the detector
       - HWHM histogram with live median marker
       - Median HWHM evolution over time
"""

import time
from typing import Optional, Callable, Dict, Any, List
import numpy as np
from scipy.signal import find_peaks
from PySide6 import QtWidgets, QtCore

from .. import config
from .. import laser_calib
from .. import Rb_calib
from ..hardware import OrcaFlashCamera
from ..acquisition_pipeline import AcquisitionSession


class _NoOpWrapper:
    """Lightweight stand-in for HDF5_BLS Wrapper so alignment calibration works without an open HDF5 file."""

    def add_other(self, *args, **kwargs):
        pass

    def add_attributes(self, *args, **kwargs):
        pass

    def add_frequency(self, *args, **kwargs):
        pass


class _CollapsibleAlignmentSection(QtWidgets.QWidget):
    """Collapsible section matching the main app's CollapsibleSection style."""

    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(parent)
        self._expanded = expanded

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        self.toggle_btn = QtWidgets.QToolButton()
        self.toggle_btn.setText(title)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.toggle_btn.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.toggle_btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.toggle_btn.setStyleSheet(
            "QToolButton { font-weight: bold; padding: 5px 8px; text-align: left; "
            "background-color: #d6eaf8; color: #1b4f72; border: 1px solid #85c1e9; border-radius: 4px; }"
            "QToolButton:hover { background-color: #ebf5fb; }"
        )
        self.toggle_btn.toggled.connect(self._on_toggled)
        outer.addWidget(self.toggle_btn)

        self.content_area = QtWidgets.QFrame()
        self.content_area.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.content_layout = QtWidgets.QVBoxLayout(self.content_area)
        self.content_layout.setContentsMargins(8, 8, 8, 8)
        self.content_layout.setSpacing(6)
        self.content_area.setVisible(expanded)
        outer.addWidget(self.content_area)

    def _on_toggled(self, checked: bool):
        self._expanded = checked
        self.toggle_btn.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        self.content_area.setVisible(checked)


def compute_laser_hwhm_map(
    frame: np.ndarray,
    freq_map: np.ndarray,
    bin_y: int = 16,
    n_peaks_per_order: int = 15,
    fsr_ghz: Optional[float] = None,
    min_peak_distance: int = 30,
) -> Dict[str, Any]:
    """
    Computes laser-line Half-Width at Half-Maximum (HWHM, in GHz) across the detector
    at `n_peaks_per_order` equi-distant vertical positions, vertically binning `bin_y` rows
    around each position (horizontal binning = 1 for maximal frequency dispersion).

    Returns a dictionary containing:
      - `x_px`, `y_px`, `hwhm_ghz`: 1D float64 arrays for every valid detected laser peak
      - `median_hwhm_ghz`, `iqr_hwhm_ghz`, `n_peaks`
      - `detector_shape`: `(H, W)` of the input frame
      - `bin_y`, `n_peaks_per_order`
    """
    img = np.asarray(frame, dtype=np.float64)
    fmap = np.asarray(freq_map, dtype=np.float64)
    h, w = img.shape[:2]

    # If the frame shape differs from freq_map (e.g. hardware binning), bin/slice freq_map to match
    if fmap.shape != (h, w):
        fh, fw = fmap.shape[:2]
        if fh >= h and fw >= w and fh % h == 0 and fw % w == 0:
            by_f = fh // h
            bx_f = fw // w
            fmap = fmap.reshape(h, by_f, w, bx_f).mean(axis=(1, 3))
        else:
            raise ValueError(
                f"Camera frame shape {img.shape} does not match calibrated frequency map shape {fmap.shape}."
            )

    by = max(1, min(int(bin_y), h))
    n_pos = max(1, int(n_peaks_per_order))
    half_lo = by // 2
    half_hi = by - half_lo

    # Select n equi-distant vertical positions and bin `by` rows around each position
    if n_pos == 1:
        y_targets = np.array([h // 2], dtype=np.int64)
    else:
        y_start = half_lo
        y_end = max(y_start, h - half_hi)
        y_targets = np.unique(np.round(np.linspace(y_start, y_end, n_pos)).astype(np.int64))

    max_hwhm = 0.45 * float(fsr_ghz) if (fsr_ghz is not None and fsr_ghz > 0) else 8.0
    min_dist = max(10, min(int(min_peak_distance), w // 6))
    max_search_px = min(100, w // 4)

    xs: List[float] = []
    ys: List[float] = []
    hwhms: List[float] = []

    for yc_int in y_targets:
        y0 = max(0, int(yc_int) - half_lo)
        y1 = min(h, y0 + by)
        if y1 <= y0:
            continue
        row = img[y0:y1, :].mean(axis=0)
        f_row = fmap[y0:y1, :].mean(axis=0)
        yc = 0.5 * (y0 + y1 - 1)

        base = float(np.percentile(row, 15.0))
        row_sub = row - base
        row_max = float(np.max(row_sub))
        if row_max <= 15.0:
            continue

        med_r = float(np.median(row_sub))
        mad = float(np.median(np.abs(row_sub - med_r)))
        prom = max(6.0 * 1.4826 * mad, 0.08 * row_max, 15.0)

        peaks, _ = find_peaks(row_sub, prominence=prom, distance=min_dist)
        if peaks.size == 0:
            continue

        for p in peaks:
            h_pk = float(row_sub[p])
            if h_pk <= 0.0:
                continue
            half = 0.5 * h_pk

            # Left half-maximum crossing with linear sub-pixel interpolation
            left_lim = max(0, p - max_search_px)
            i_l = p
            while i_l > left_lim and row_sub[i_l] > half:
                i_l -= 1
            if row_sub[i_l] > half or i_l == p:
                continue
            denom_l = float(row_sub[i_l + 1] - row_sub[i_l])
            frac_l = (half - float(row_sub[i_l])) / denom_l if denom_l != 0.0 else 0.0
            frac_l = float(np.clip(frac_l, 0.0, 1.0))
            f_left = float(f_row[i_l]) + frac_l * float(f_row[i_l + 1] - f_row[i_l])

            # Right half-maximum crossing with linear sub-pixel interpolation
            right_lim = min(w - 1, p + max_search_px)
            i_r = p
            while i_r < right_lim and row_sub[i_r] > half:
                i_r += 1
            if row_sub[i_r] > half or i_r == p:
                continue
            denom_r = float(row_sub[i_r - 1] - row_sub[i_r])
            frac_r = (half - float(row_sub[i_r])) / denom_r if denom_r != 0.0 else 0.0
            frac_r = float(np.clip(frac_r, 0.0, 1.0))
            f_right = float(f_row[i_r]) + frac_r * float(f_row[i_r - 1] - f_row[i_r])

            hwhm = 0.5 * abs(f_right - f_left)
            if 0.002 < hwhm < max_hwhm and np.isfinite(hwhm):
                xs.append(float(p))
                ys.append(yc)
                hwhms.append(hwhm)

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    w_arr = np.asarray(hwhms, dtype=np.float64)

    if w_arr.size > 0:
        med_hwhm = float(np.median(w_arr))
        q25, q75 = np.percentile(w_arr, [25.0, 75.0])
        iqr_hwhm = float(q75 - q25)
    else:
        med_hwhm = float("nan")
        iqr_hwhm = float("nan")

    return {
        "x_px": x_arr,
        "y_px": y_arr,
        "hwhm_ghz": w_arr,
        "median_hwhm_ghz": med_hwhm,
        "iqr_hwhm_ghz": iqr_hwhm,
        "n_peaks": int(w_arr.size),
        "detector_shape": (h, w),
        "bin_y": by,
        "n_peaks_per_order": n_pos,
    }


class _AlignmentSnapWorker(QtCore.QThread):
    """Captures a single Laser or Rubidium frame directly from the Orca camera (no HDF5 required)."""

    sig_done = QtCore.Signal(str, object, float, int, int)
    sig_error = QtCore.Signal(str, str)
    sig_log = QtCore.Signal(str)

    def __init__(
        self,
        camera: OrcaFlashCamera,
        role: str,
        exposure_ms: float,
        n_avg: int = 1,
        parent=None,
    ):
        super().__init__(parent)
        self.camera = camera
        self.role = role
        self.exposure_ms = float(exposure_ms)
        self.n_avg = max(1, int(n_avg))

    def run(self):
        try:
            self.sig_log.emit(
                f"Alignment: Capturing {self.role} ({self.exposure_ms:.2f} ms, avg {self.n_avg})..."
            )
            self.camera.set_exposure(self.exposure_ms * 1e-3)
            self.camera.set_frame_averaging(self.n_avg)
            frame = self.camera.snap_frame(n_frames=self.n_avg)
            st = self.camera.get_status()
            exp_s = float(st.get("exposure_s") or (self.exposure_ms * 1e-3))
            binning = int(st.get("roi", (0, 2048, 0, 2048, 1, 1))[4])
            self.sig_log.emit(f"Alignment: Captured {self.role} frame {frame.shape}.")
            self.sig_done.emit(self.role, frame, exp_s, self.n_avg, binning)
        except Exception as exc:
            self.sig_error.emit(f"Capture Error ({self.role})", str(exc))


class _AlignmentFreqCalibWorker(QtCore.QThread):
    """Runs Laser + Rubidium frequency-axis calibration in memory (no HDF5 file required)."""

    sig_calibrated = QtCore.Signal(object, object)  # (laser_res, rb_res)
    sig_error = QtCore.Signal(str, str)
    sig_log = QtCore.Signal(str)

    def __init__(self, laser_img: np.ndarray, rb_img: np.ndarray, parent=None):
        super().__init__(parent)
        self.laser_img = np.asarray(laser_img, dtype=np.float64)
        self.rb_img = np.asarray(rb_img, dtype=np.float64)

    def run(self):
        try:
            if self.laser_img.shape != self.rb_img.shape:
                raise ValueError(
                    f"Laser shape {self.laser_img.shape} does not match Rubidium shape {self.rb_img.shape}."
                )
            noop = _NoOpWrapper()
            h, w = self.laser_img.shape

            # 1. Laser gnomonic geometry & 2D anamorphic order surface
            self.sig_log.emit("Alignment: Running Laser fringe calibration...")
            y_center = int(config.Y_CENTER_LASER)
            if y_center >= h - 10 or y_center < 10:
                y_center = h // 2
            dy_c = min(int(config.DY_LASER), max(5, h // 6))
            dist_p = min(
                int(config.DISTANCE_PEAKS_LASER),
                max(10, w // (max(2, int(config.NB_LASER_MODES)) + 2)),
            )

            data_sub, base_2d = laser_calib.denoise_laser(
                noop,
                "align/laser",
                self.laser_img,
                scale=int(config.SCALE_LASER),
                ksize_structuring_elements=int(config.KSIZE_STRUCTURING_ELEMENTS_LASER),
                ksize_blur=int(config.KSIZE_BLUR_LASER),
            )
            peaks, points, avg_row = laser_calib.extract_laser_fringes(
                noop,
                "align/laser",
                data_sub,
                y_center_laser=y_center,
                dy_laser=dy_c,
                nb_laser_modes=int(config.NB_LASER_MODES),
                distance_peaks=dist_p,
                dy_trace=config.DY_TRACE,
                var_trace=config.VAR_TRACE,
            )
            if len(points) < 2:
                raise RuntimeError(
                    f"Only {len(points)} laser fringe(s) detected. Check laser exposure/contrast."
                )
            ref_fringes, ax, axs, ay, ak = laser_calib.refine_laser_fringes(
                noop,
                "align/laser",
                points,
                self.laser_img,
                data_sub,
                w_sub=config.W_SUB,
                saturation_limit=config.SATURATION_LIMIT,
                min_net_amp=config.MIN_NET_AMP,
            )
            if len(ref_fringes) < 2:
                raise RuntimeError(
                    f"Only {len(ref_fringes)} fringe(s) survived refinement (check saturation or low signal)."
                )
            x0_fit, y0_fit, xc_gnom, yc_gnom = laser_calib.fit_vipa_geometry(
                noop,
                "align/laser",
                ref_fringes,
                ax,
                ay,
                ak,
                f_px=config.F_PX_DEFAULT,
                phi_rad=config.VIPA_TILT_ANGLE,
                n_r=config.N_FUSED_SILICA_780,
            )
            calib_res = laser_calib.calibrate_anamorphic_order_surface(
                noop,
                "align/laser",
                ax,
                axs,
                ay,
                ak,
                x0_fit,
                y0_fit,
                f_px=config.F_PX_DEFAULT,
                phi_rad=config.VIPA_TILT_ANGLE,
                n_r=config.N_FUSED_SILICA_780,
                h_img=h,
                nb_laser_modes=len(ref_fringes),
                fsr_vipa=config.FSR_VIPA,
                deg=4,
            )
            laser_res = {
                "data_raw": self.laser_img,
                "data_subtracted": data_sub,
                "baseline_2d": base_2d,
                "peaks": peaks,
                "points": points,
                "average_row": avg_row,
                "y_center_laser": y_center,
                "dy_laser": dy_c,
                "refined_fringes": ref_fringes,
                "all_x_laser": ax,
                "all_x_laser_smooth": axs,
                "all_y_laser": ay,
                "all_k_laser": ak,
                "x0_fit": x0_fit,
                "y0_fit": y0_fit,
                "xc_gnom": xc_gnom,
                "yc_gnom": yc_gnom,
            }
            laser_res.update(calib_res)

            # 2. Rubidium absorption & 2D frequency map
            self.sig_log.emit("Alignment: Running Rubidium FSR & 2D Frequency Map calibration...")
            det_table_MHz, trans_table, trans_fast = Rb_calib.create_rubidium_reference_table(
                T_cell=70.0, L_cell=0.07
            )
            data_abs, base_abs = Rb_calib.denoise_rb(
                noop,
                "align/rb",
                self.rb_img,
                scale=9,
                ksize_structuring_elements=3,
                ksize_blur=11,
            )
            profiles_2d, radius_axis, avg_spec_r, phi_order_r = Rb_calib.extract_radial_absorption_profile(
                data_abs,
                xc_gnom=xc_gnom,
                yc_gnom=yc_gnom,
                y0_fit=y0_fit,
                c_2d_order=laser_res["c_2d_order"],
                g_mean_ref=laser_res["g_mean_ref"],
                g_std_ref=laser_res["g_std_ref"],
                L_y=laser_res["L_y"],
                f_px=config.F_PX_DEFAULT,
                phi_rad=config.VIPA_TILT_ANGLE,
                n_r=config.N_FUSED_SILICA_780,
                num_angles=1000,
            )
            fsr_res = Rb_calib.calibrate_fsr_and_offset(
                noop,
                "align/rb",
                laser_res["g_bar"],
                laser_res["q_orders"],
                phi_order_r,
                avg_spec_r,
                trans_fast,
                nu_0=config.nu_0,
                fit_window_ghz=10.0,
                delta_nu_laser_offset=0.0,
            )
            freq_map, phi_order_map, xi_elastic = Rb_calib.compute_and_save_frequency_map(
                wrapper=noop,
                path_group="align/rb",
                img_shape=data_abs.shape,
                x0_fit=x0_fit,
                y0_fit=y0_fit,
                xc_gnom=xc_gnom,
                yc_gnom=yc_gnom,
                c_2d_order=laser_res["c_2d_order"],
                g_mean_ref=laser_res["g_mean_ref"],
                g_std_ref=laser_res["g_std_ref"],
                L_y=laser_res["L_y"],
                FSR_cal=fsr_res["FSR_cal"],
                delta_nu_opt=fsr_res["delta_nu_opt"],
                rb_lock_offset_ghz=1.323,
                f_px=config.F_PX_DEFAULT,
                phi_rad=config.VIPA_TILT_ANGLE,
                n_r=config.N_FUSED_SILICA_780,
            )
            rb_res = {
                "data_raw": self.rb_img,
                "data_absorption": data_abs,
                "baseline_absorption": base_abs,
                "det_table_MHz": det_table_MHz,
                "trans_table": trans_table,
                "trans_fast": trans_fast,
                "profiles_2d": profiles_2d,
                "radius_axis": radius_axis,
                "avg_spectrum_radius": avg_spec_r,
                "phi_order_r": phi_order_r,
                "freq_map": freq_map,
                "phi_order_map": phi_order_map,
                "xi_elastic": float(xi_elastic),
            }
            rb_res.update(fsr_res)
            self.sig_log.emit(
                f"Alignment: Frequency axis calibrated (FSR = {rb_res['FSR_cal']:.4f} GHz, "
                f"Δν = {rb_res['delta_nu_opt']:.4f} GHz)."
            )
            self.sig_calibrated.emit(laser_res, rb_res)
        except Exception as exc:
            self.sig_error.emit("Frequency Axis Calibration Error", str(exc))


class _LastLensWizardWorker(QtCore.QThread):
    """Continuously snaps laser frames and computes the laser-line HWHM map & median in real time."""

    sig_update = QtCore.Signal(object, float)  # (hwhm_result_dict, elapsed_s)
    sig_error = QtCore.Signal(str, str)
    sig_log = QtCore.Signal(str)

    def __init__(
        self,
        camera: OrcaFlashCamera,
        freq_map: np.ndarray,
        fsr_ghz: Optional[float],
        exposure_ms: float,
        bin_y: int,
        n_peaks_per_order: int = 15,
        parent=None,
    ):
        super().__init__(parent)
        self.camera = camera
        self.freq_map = np.asarray(freq_map, dtype=np.float64)
        self.fsr_ghz = fsr_ghz
        self._exposure_ms = float(exposure_ms)
        self._bin_y = max(1, int(bin_y))
        self._n_peaks_per_order = max(1, int(n_peaks_per_order))
        self._exposure_dirty = True
        self._stop_flag = False

    def set_live_params(
        self,
        exposure_ms: Optional[float] = None,
        bin_y: Optional[int] = None,
        n_peaks_per_order: Optional[int] = None,
    ):
        if exposure_ms is not None and abs(float(exposure_ms) - self._exposure_ms) > 1e-6:
            self._exposure_ms = float(exposure_ms)
            self._exposure_dirty = True
        if bin_y is not None:
            self._bin_y = max(1, int(bin_y))
        if n_peaks_per_order is not None:
            self._n_peaks_per_order = max(1, int(n_peaks_per_order))

    def request_stop(self):
        self._stop_flag = True

    def run(self):
        t0 = time.monotonic()
        self.sig_log.emit("Last lens alignment wizard started.")
        try:
            self.camera.set_frame_averaging(1)
            while not self._stop_flag:
                if self._exposure_dirty:
                    self.camera.set_exposure(self._exposure_ms * 1e-3)
                    self._exposure_dirty = False

                frame = self.camera.snap_frame(n_frames=1, log_acquisition=False)
                if self._stop_flag:
                    break

                res = compute_laser_hwhm_map(
                    frame=frame,
                    freq_map=self.freq_map,
                    bin_y=self._bin_y,
                    n_peaks_per_order=self._n_peaks_per_order,
                    fsr_ghz=self.fsr_ghz,
                )
                elapsed_s = time.monotonic() - t0
                self.sig_update.emit(res, elapsed_s)
                self.msleep(15)
        except Exception as exc:
            self.sig_error.emit("Last Lens Alignment Wizard Error", str(exc))
        finally:
            self.sig_log.emit("Last lens alignment wizard stopped.")


class AlignmentWidget(QtWidgets.QWidget):
    """
    Alignment tab containing collapsible live alignment sections.
    Currently includes:
      - "Last lens alignment" (Laser + Rb calibration -> live laser-line HWHM map, histogram & median vs time)
    """

    sig_log = QtCore.Signal(str)
    sig_display_frame = QtCore.Signal(object, object, float, int, int)
    sig_show_rb_diagnostics = QtCore.Signal(object, str)
    sig_update_last_lens_view = QtCore.Signal(object, object, object)  # (res_dict, time_s_arr, median_arr)
    sig_camera_updated = QtCore.Signal()

    def __init__(
        self,
        camera: OrcaFlashCamera,
        session: AcquisitionSession,
        stop_live_callback: Callable[[], None],
        parent=None,
    ):
        super().__init__(parent)
        self.camera = camera
        self.session = session
        self._stop_live_cb = stop_live_callback

        # Last lens alignment state
        self._laser_img: Optional[np.ndarray] = None
        self._rb_img: Optional[np.ndarray] = None
        self._laser_res: Optional[Dict[str, Any]] = None
        self._rb_res: Optional[Dict[str, Any]] = None

        self._time_history: List[float] = []
        self._median_history: List[float] = []
        self._best_median: float = float("inf")

        self._snap_worker: Optional[_AlignmentSnapWorker] = None
        self._calib_worker: Optional[_AlignmentFreqCalibWorker] = None
        self._wizard_worker: Optional[_LastLensWizardWorker] = None

        self._build_ui()
        self._refresh_ui_states()

    # ==========================================================================
    # UI Construction
    # ==========================================================================

    def _build_ui(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        content = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(content)
        vbox.setContentsMargins(4, 4, 4, 4)
        vbox.setSpacing(8)

        # Collapsible Section 1: Last lens alignment
        self.sec_last_lens = _CollapsibleAlignmentSection("Last lens alignment", expanded=True)
        self._populate_last_lens_section(self.sec_last_lens.content_layout)
        vbox.addWidget(self.sec_last_lens)

        vbox.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll)

    @staticmethod
    def _make_divider(title: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(f"<b>{title}</b>")
        lbl.setStyleSheet(
            "color: #1565c0; border-bottom: 1px solid #cfd8dc; padding-top: 4px; padding-bottom: 2px;"
        )
        return lbl

    def _populate_last_lens_section(self, layout: QtWidgets.QVBoxLayout):
        # 1. Capture Rubidium & Laser spectra
        layout.addWidget(self._make_divider("1. Capture Calibration Spectra"))

        # Laser row
        las_row = QtWidgets.QHBoxLayout()
        las_row.addWidget(QtWidgets.QLabel("Laser:"))
        self.spin_las_exp = QtWidgets.QDoubleSpinBox()
        self.spin_las_exp.setDecimals(2)
        self.spin_las_exp.setRange(0.02, 30000.0)
        self.spin_las_exp.setValue(20.0)
        self.spin_las_exp.setSuffix(" ms")
        las_row.addWidget(self.spin_las_exp)

        self.btn_acq_laser = QtWidgets.QPushButton("Acquire Laser")
        self.btn_acq_laser.clicked.connect(lambda: self._on_capture_cal("laser"))
        las_row.addWidget(self.btn_acq_laser)

        self.lbl_laser_status = QtWidgets.QLabel("PENDING")
        self.lbl_laser_status.setAlignment(QtCore.Qt.AlignCenter)
        self.lbl_laser_status.setMinimumWidth(86)
        las_row.addWidget(self.lbl_laser_status)
        las_row.addStretch()
        layout.addLayout(las_row)

        # Rubidium row
        rb_row = QtWidgets.QHBoxLayout()
        rb_row.addWidget(QtWidgets.QLabel("Rubidium:"))
        self.spin_rb_exp = QtWidgets.QDoubleSpinBox()
        self.spin_rb_exp.setDecimals(2)
        self.spin_rb_exp.setRange(0.02, 30000.0)
        self.spin_rb_exp.setValue(100.0)
        self.spin_rb_exp.setSuffix(" ms")
        rb_row.addWidget(self.spin_rb_exp)

        self.btn_acq_rb = QtWidgets.QPushButton("Acquire Rubidium")
        self.btn_acq_rb.clicked.connect(lambda: self._on_capture_cal("rb"))
        rb_row.addWidget(self.btn_acq_rb)

        self.lbl_rb_status = QtWidgets.QLabel("PENDING")
        self.lbl_rb_status.setAlignment(QtCore.Qt.AlignCenter)
        self.lbl_rb_status.setMinimumWidth(86)
        rb_row.addWidget(self.lbl_rb_status)
        rb_row.addStretch()
        layout.addLayout(rb_row)

        # 2. Frequency Axis Calibration
        layout.addWidget(self._make_divider("2. Frequency Axis Calibration"))

        cal_row = QtWidgets.QHBoxLayout()
        self.btn_cal_freq = QtWidgets.QPushButton("Calibrate Frequency Axis")
        self.btn_cal_freq.setStyleSheet("background-color: #0277bd; color: white; font-weight: bold;")
        self.btn_cal_freq.clicked.connect(self._on_calibrate_freq)
        cal_row.addWidget(self.btn_cal_freq)

        self.btn_use_session_cal = QtWidgets.QPushButton("Use Session Calib")
        self.btn_use_session_cal.setToolTip(
            "Reuse the calibrated 2D frequency map already computed in Mapping / Time Evolution."
        )
        self.btn_use_session_cal.clicked.connect(self._on_use_session_calib)
        cal_row.addWidget(self.btn_use_session_cal)

        self.lbl_freq_status = QtWidgets.QLabel("PENDING")
        self.lbl_freq_status.setAlignment(QtCore.Qt.AlignCenter)
        self.lbl_freq_status.setMinimumWidth(110)
        cal_row.addWidget(self.lbl_freq_status)
        cal_row.addStretch()
        layout.addLayout(cal_row)

        # 3. Live Wizard Controls (Exposure, Vertical Binning, Wizard button)
        layout.addWidget(self._make_divider("3. Live Half-Width Alignment Wizard"))

        param_row = QtWidgets.QHBoxLayout()
        param_row.addWidget(QtWidgets.QLabel("Exposure:"))
        self.spin_wiz_exp = QtWidgets.QDoubleSpinBox()
        self.spin_wiz_exp.setDecimals(2)
        self.spin_wiz_exp.setRange(0.02, 30000.0)
        self.spin_wiz_exp.setValue(20.0)
        self.spin_wiz_exp.setSuffix(" ms")
        self.spin_wiz_exp.valueChanged.connect(self._on_live_param_changed)
        param_row.addWidget(self.spin_wiz_exp)

        param_row.addWidget(QtWidgets.QLabel("Vertical Binning:"))
        self.spin_bin_y = QtWidgets.QSpinBox()
        self.spin_bin_y.setRange(1, 256)
        self.spin_bin_y.setValue(16)
        self.spin_bin_y.setSuffix(" px")
        self.spin_bin_y.setToolTip(
            "Number of rows averaged vertically around each selected position "
            "(horizontal binning is fixed at 1 px to preserve full frequency dispersion)."
        )
        self.spin_bin_y.valueChanged.connect(self._on_live_param_changed)
        param_row.addWidget(self.spin_bin_y)
        param_row.addStretch()
        layout.addLayout(param_row)

        peaks_row = QtWidgets.QHBoxLayout()
        peaks_row.addWidget(QtWidgets.QLabel("Peaks / order:"))
        self.spin_n_peaks_per_order = QtWidgets.QSpinBox()
        self.spin_n_peaks_per_order.setRange(1, 256)
        self.spin_n_peaks_per_order.setValue(15)
        self.spin_n_peaks_per_order.setToolTip(
            "Number of equi-distant vertical positions fitted per VIPA order across the detector."
        )
        self.spin_n_peaks_per_order.valueChanged.connect(self._on_live_param_changed)
        peaks_row.addWidget(self.spin_n_peaks_per_order)

        lbl_hbin = QtWidgets.QLabel("(H bin = 1 px)")
        lbl_hbin.setStyleSheet("font-size: 11px; color: #546e7a;")
        peaks_row.addWidget(lbl_hbin)
        peaks_row.addStretch()
        layout.addLayout(peaks_row)

        wiz_row = QtWidgets.QHBoxLayout()
        self.btn_wizard = QtWidgets.QPushButton("▶ Wizard")
        self.btn_wizard.setMinimumHeight(32)
        self.btn_wizard.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; padding: 4px 14px;"
        )
        self.btn_wizard.clicked.connect(self._on_toggle_wizard)
        wiz_row.addWidget(self.btn_wizard)

        self.btn_reset_history = QtWidgets.QPushButton("Reset Median Trace")
        self.btn_reset_history.clicked.connect(self._on_reset_history)
        wiz_row.addWidget(self.btn_reset_history)
        wiz_row.addStretch()
        layout.addLayout(wiz_row)

        self.lbl_wizard_readout = QtWidgets.QLabel(
            "Capture Laser & Rubidium spectra and calibrate the frequency axis to enable the Wizard."
        )
        self.lbl_wizard_readout.setWordWrap(True)
        self.lbl_wizard_readout.setStyleSheet(
            "background-color: #eceff1; color: #37474f; border: 1px solid #cfd8dc; "
            "border-radius: 4px; padding: 6px 8px; font-size: 11px; font-weight: bold;"
        )
        layout.addWidget(self.lbl_wizard_readout)

    # ==========================================================================
    # Session Sync & Public Stop Hook
    # ==========================================================================

    def refresh_from_session(self):
        """Updates availability of the 'Use Session Calib' button when session calibrations change."""
        if self._rb_res is None and self.session.rb_calib_result is not None:
            self._laser_res = self.session.laser_calib_result
            self._rb_res = self.session.rb_calib_result
            if self.session.laser_image is not None and self._laser_img is None:
                self._laser_img = np.array(self.session.laser_image, copy=True)
            if self.session.rb_image is not None and self._rb_img is None:
                self._rb_img = np.array(self.session.rb_image, copy=True)
        self._refresh_ui_states()

    def is_wizard_running(self) -> bool:
        return self._wizard_worker is not None and self._wizard_worker.isRunning()

    def stop_wizard_if_running(self):
        if self._wizard_worker is not None and self._wizard_worker.isRunning():
            self._wizard_worker.request_stop()
            self._wizard_worker.wait(3000)
            self._refresh_ui_states()

    # ==========================================================================
    # Handlers
    # ==========================================================================

    def _on_capture_cal(self, role: str):
        if self._is_busy():
            return
        if not self.camera.is_connected:
            QtWidgets.QMessageBox.warning(
                self, "Camera Not Connected", "Please connect the Spectrometer camera in the 'Hardware' tab first."
            )
            return
        self._stop_live_cb()
        exp_ms = self.spin_las_exp.value() if role == "laser" else self.spin_rb_exp.value()
        self._snap_worker = _AlignmentSnapWorker(
            camera=self.camera,
            role=role,
            exposure_ms=exp_ms,
            n_avg=1,
            parent=self,
        )
        self._snap_worker.sig_log.connect(self.sig_log.emit)
        self._snap_worker.sig_done.connect(self._on_cal_captured)
        self._snap_worker.sig_error.connect(self._on_worker_error)
        self._snap_worker.finished.connect(self._refresh_ui_states)
        self._refresh_ui_states()
        self._snap_worker.start()

    @QtCore.Slot(str, object, float, int, int)
    def _on_cal_captured(self, role: str, frame, exp_s: float, n_avg: int, binning: int):
        if role == "laser":
            self._laser_img = np.array(frame, copy=True)
            self._laser_res = None
            self._rb_res = None
            self.spin_wiz_exp.setValue(exp_s * 1e3)
        else:
            self._rb_img = np.array(frame, copy=True)
            self._rb_res = None
        self.sig_camera_updated.emit()
        self.sig_display_frame.emit(frame, None, exp_s, n_avg, binning)
        self._refresh_ui_states()

    def _on_calibrate_freq(self):
        if self._is_busy() or self._laser_img is None or self._rb_img is None:
            return
        self._calib_worker = _AlignmentFreqCalibWorker(
            laser_img=self._laser_img,
            rb_img=self._rb_img,
            parent=self,
        )
        self._calib_worker.sig_log.connect(self.sig_log.emit)
        self._calib_worker.sig_calibrated.connect(self._on_freq_calibrated)
        self._calib_worker.sig_error.connect(self._on_worker_error)
        self._calib_worker.finished.connect(self._refresh_ui_states)
        self._refresh_ui_states()
        self._calib_worker.start()

    @QtCore.Slot(object, object)
    def _on_freq_calibrated(self, laser_res: dict, rb_res: dict):
        self._laser_res = laser_res
        self._rb_res = rb_res
        self.sig_show_rb_diagnostics.emit(rb_res, "fsr_fit")
        self._refresh_ui_states()

    def _on_use_session_calib(self):
        if self.session.rb_calib_result is None:
            return
        self._laser_res = self.session.laser_calib_result
        self._rb_res = self.session.rb_calib_result
        if self.session.laser_image is not None:
            self._laser_img = np.array(self.session.laser_image, copy=True)
        if self.session.rb_image is not None:
            self._rb_img = np.array(self.session.rb_image, copy=True)
        self.sig_log.emit("Alignment: Loaded calibrated frequency axis from active session.")
        self._refresh_ui_states()

    def _on_toggle_wizard(self):
        if self.is_wizard_running():
            self.stop_wizard_if_running()
            return
        if self._rb_res is None or "freq_map" not in self._rb_res:
            return
        if not self.camera.is_connected:
            QtWidgets.QMessageBox.warning(
                self, "Camera Not Connected", "Please connect the Spectrometer camera in the 'Hardware' tab first."
            )
            return

        self._stop_live_cb()
        self._time_history.clear()
        self._median_history.clear()
        self._best_median = float("inf")

        self._wizard_worker = _LastLensWizardWorker(
            camera=self.camera,
            freq_map=self._rb_res["freq_map"],
            fsr_ghz=self._rb_res.get("FSR_cal"),
            exposure_ms=self.spin_wiz_exp.value(),
            bin_y=self.spin_bin_y.value(),
            n_peaks_per_order=self.spin_n_peaks_per_order.value(),
            parent=self,
        )
        self._wizard_worker.sig_log.connect(self.sig_log.emit)
        self._wizard_worker.sig_update.connect(self._on_wizard_update)
        self._wizard_worker.sig_error.connect(self._on_worker_error)
        self._wizard_worker.finished.connect(self._on_wizard_finished)
        self._wizard_worker.start()
        self._refresh_ui_states()

    @QtCore.Slot(object, float)
    def _on_wizard_update(self, res: dict, elapsed_s: float):
        med = float(res["median_hwhm_ghz"])
        iqr = float(res["iqr_hwhm_ghz"])
        n_pk = int(res["n_peaks"])

        if np.isfinite(med):
            self._time_history.append(float(elapsed_s))
            self._median_history.append(med)
            if med < self._best_median:
                self._best_median = med

        t_arr = np.asarray(self._time_history, dtype=np.float64)
        m_arr = np.asarray(self._median_history, dtype=np.float64)

        if np.isfinite(med):
            best_str = f"{self._best_median * 1e3:.1f} MHz" if np.isfinite(self._best_median) else "—"
            self.lbl_wizard_readout.setText(
                f"Median HWHM: {med:.4f} GHz ({med * 1e3:.1f} MHz)  |  "
                f"Best: {best_str}  |  IQR: {iqr * 1e3:.1f} MHz  |  Peaks: {n_pk}"
            )
            self.lbl_wizard_readout.setStyleSheet(
                "background-color: #e8f5e9; color: #1b5e20; border: 1px solid #81c784; "
                "border-radius: 4px; padding: 6px 8px; font-size: 11px; font-weight: bold;"
            )
        else:
            self.lbl_wizard_readout.setText(
                f"No laser peaks detected (bin_y={res['bin_y']} px). Adjust exposure or laser alignment."
            )
            self.lbl_wizard_readout.setStyleSheet(
                "background-color: #fff8e1; color: #e65100; border: 1px solid #ffcc80; "
                "border-radius: 4px; padding: 6px 8px; font-size: 11px; font-weight: bold;"
            )

        self.sig_update_last_lens_view.emit(res, t_arr, m_arr)

    def _on_wizard_finished(self):
        self.sig_camera_updated.emit()
        self._refresh_ui_states()

    def _on_live_param_changed(self):
        if self._wizard_worker is not None and self._wizard_worker.isRunning():
            self._wizard_worker.set_live_params(
                exposure_ms=self.spin_wiz_exp.value(),
                bin_y=self.spin_bin_y.value(),
                n_peaks_per_order=self.spin_n_peaks_per_order.value(),
            )

    def _on_reset_history(self):
        self._time_history.clear()
        self._median_history.clear()
        self._best_median = float("inf")

    def _on_worker_error(self, title: str, message: str):
        self.sig_log.emit(f"ERROR ({title}): {message}")
        QtWidgets.QMessageBox.warning(self, title, message)

    # ==========================================================================
    # UI State Management
    # ==========================================================================

    def _is_busy(self) -> bool:
        for w in (self._snap_worker, self._calib_worker, self._wizard_worker):
            if w is not None and w.isRunning():
                return True
        return False

    def _refresh_ui_states(self):
        def _badge(lbl: QtWidgets.QLabel, ok: bool, ok_txt: str, bad_txt: str = "PENDING"):
            lbl.setText(ok_txt if ok else bad_txt)
            bg = "#2e7d32" if ok else "#455a64"
            fg = "white" if ok else "#cfd8dc"
            lbl.setStyleSheet(
                f"background-color: {bg}; color: {fg}; font-weight: bold; border-radius: 3px; padding: 2px 6px;"
            )

        has_las = self._laser_img is not None
        has_rb = self._rb_img is not None
        has_freq = self._rb_res is not None and ("freq_map" in self._rb_res)
        wiz_running = self.is_wizard_running()
        busy_other = (
            (self._snap_worker is not None and self._snap_worker.isRunning())
            or (self._calib_worker is not None and self._calib_worker.isRunning())
        )

        _badge(self.lbl_laser_status, has_las, "✓ CAPTURED")
        _badge(self.lbl_rb_status, has_rb, "✓ CAPTURED")
        if has_freq:
            fsr = self._rb_res.get("FSR_cal")
            fsr_txt = f"✓ {fsr:.2f} GHz" if fsr is not None else "✓ CALIBRATED"
            _badge(self.lbl_freq_status, True, fsr_txt)
        else:
            _badge(self.lbl_freq_status, False, "✓ CALIBRATED")

        self.btn_acq_laser.setEnabled(not wiz_running and not busy_other)
        self.btn_acq_rb.setEnabled(not wiz_running and not busy_other)
        self.btn_cal_freq.setEnabled(has_las and has_rb and not wiz_running and not busy_other)
        self.btn_use_session_cal.setEnabled(
            self.session.rb_calib_result is not None and not wiz_running and not busy_other
        )

        self.btn_wizard.setEnabled(has_freq and not busy_other)
        if wiz_running:
            self.btn_wizard.setText("■ Stop Wizard")
            self.btn_wizard.setStyleSheet(
                "background-color: #c62828; color: white; font-weight: bold; padding: 4px 14px;"
            )
        else:
            self.btn_wizard.setText("▶ Wizard")
            self.btn_wizard.setStyleSheet(
                "background-color: #2e7d32; color: white; font-weight: bold; padding: 4px 14px;"
            )
            if has_freq and not self._median_history:
                self.lbl_wizard_readout.setText(
                    "Frequency axis calibrated. Click '▶ Wizard' to start real-time laser HWHM alignment."
                )
                self.lbl_wizard_readout.setStyleSheet(
                    "background-color: #e3f2fd; color: #0d47a1; border: 1px solid #90caf9; "
                    "border-radius: 4px; padding: 6px 8px; font-size: 11px; font-weight: bold;"
                )
