"""Subtitle controls; preserve the existing widget keys and rendering order."""

import html
import os
import re

import streamlit as st

from app.config import config
from app.services import video
from webui.components.grouped_select import grouped_selectbox
from webui.core.settings import _saved_ui_bool, _saved_ui_color, _saved_ui_number, _set_runtime_config
from webui.core.widgets import _set_stable_widget_value, localized_widget_key, render_studio_panel_header, stable_selectbox
from webui.features.subtitle.font_catalog import discover_fonts, font_choices


DEFAULT_SUBTITLE_SETTINGS = {
    "subtitle_enabled": True,
    "font_name": "MicrosoftYaHeiBold.ttc",
    "subtitle_position": "bottom",
    "subtitle_display_mode": "sentence",
    "subtitle_animation": "none",
    "custom_position": 70.0,
    "text_fore_color": "#FFFFFF",
    "font_size": 60,
    "stroke_color": "#000000",
    "stroke_width": 1.5,
    "subtitle_background_enabled": False,
    "subtitle_background_color": "#000000",
    "rounded_subtitle_background": False,
}

_INDIC_FONT_CANDIDATES = {
    "bn": ("NotoSansBengali-Regular.ttf", "bengali"),
    "hi": ("NotoSansDevanagari-Regular.ttf", "devanagari"),
}
_NON_INDIC_DEFAULT_FONTS = frozenset({"MicrosoftYaHeiBold.ttc", "STHeitiMedium.ttc"})


def preferred_font_for_language(video_language: str, available_fonts: list[str]) -> str | None:
    """Return a Bengali/Devanagari-capable subtitle font for bn-IN / hi-IN scripts."""
    base_lang = str(video_language or "").strip().lower().replace("_", "-").split("-", 1)[0]
    candidate = _INDIC_FONT_CANDIDATES.get(base_lang)
    if not candidate or not available_fonts:
        return None
    exact_name, token = candidate
    if exact_name in available_fonts:
        return exact_name
    for font_name in available_fonts:
        if token in font_name.lower():
            return font_name
    return None

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


def _safe_hex_color(value, fallback: str) -> str:
    candidate = str(value or "").strip()
    return candidate if _HEX_COLOR_RE.match(candidate) else fallback


def _render_subtitle_specimen_preview(params) -> None:
    """Render a compact live typography specimen reflecting active subtitle styling."""
    enabled = bool(getattr(params, "subtitle_enabled", True))
    fg = _safe_hex_color(getattr(params, "text_fore_color", "#FFFFFF"), "#FFFFFF")
    stroke = _safe_hex_color(getattr(params, "stroke_color", "#000000"), "#000000")
    stroke_w = max(0.0, min(10.0, float(getattr(params, "stroke_width", 1.5) or 0.0)))
    font_size = max(30, min(100, int(getattr(params, "font_size", 60) or 60)))
    scaled_px = round(13 + ((font_size - 30) / 70.0) * 9, 1)
    bg_raw = getattr(params, "text_background_color", False)
    bg_css = _safe_hex_color(bg_raw, "transparent") if isinstance(bg_raw, str) and bg_raw else "transparent"
    rounded = bool(getattr(params, "rounded_subtitle_background", False))
    radius_css = "0.45rem" if rounded and bg_css != "transparent" else ("0.15rem" if bg_css != "transparent" else "0")
    pad_css = "0.22rem 0.55rem" if bg_css != "transparent" else "0.1rem 0.25rem"
    position = str(getattr(params, "subtitle_position", "bottom") or "bottom").lower()
    align_css = {"top": "flex-start", "center": "center"}.get(position, "flex-end")
    shadow_px = round(min(2.4, stroke_w * 0.35), 2)
    text_shadow = (
        f"0 0 {shadow_px}px {stroke}, "
        f"{shadow_px}px {shadow_px}px 0 {stroke}, "
        f"-{shadow_px}px -{shadow_px}px 0 {stroke}, "
        f"{shadow_px}px -{shadow_px}px 0 {stroke}, "
        f"-{shadow_px}px {shadow_px}px 0 {stroke}"
        if stroke_w > 0
        else "0 2px 6px rgba(0, 0, 0, 0.65)"
    )
    sample_raw = str(getattr(params, "video_subject", "") or "").strip()
    sample_text = (sample_raw[:34] + "…") if len(sample_raw) > 34 else (sample_raw or "Cinema Subtitle Preview")
    dim_class = "" if enabled else " is-disabled"
    font_label = html.escape(str(getattr(params, "font_name", "") or ""))
    st.html(
        f'<div class="mpt-subtitle-specimen{dim_class}" aria-hidden="true">'
        '<div class="mpt-subtitle-specimen__meta">'
        '<span>SAFE FRAME</span>'
        f'<span>{font_size}px · {font_label}</span>'
        "</div>"
        f'<div class="mpt-subtitle-specimen__stage" style="align-items:{align_css};">'
        f'<span class="mpt-subtitle-specimen__line" style="'
        f"color:{fg};font-size:{scaled_px}px;background:{bg_css};"
        f"border-radius:{radius_css};padding:{pad_css};text-shadow:{text_shadow};"
        f'">{html.escape(sample_text)}</span>'
        "</div>"
        "</div>"
    )


@st.cache_data(ttl=30, show_spinner=False)
def get_all_fonts(font_dir):
    return discover_fonts(font_dir)


def reset_subtitle_settings():
    """恢复 WebUI 字幕控件和持久化配置中的默认值。"""
    defaults = DEFAULT_SUBTITLE_SETTINGS
    st.session_state["subtitle_enabled_checkbox"] = defaults["subtitle_enabled"]
    _set_stable_widget_value("font_name_select", defaults["font_name"])
    _set_stable_widget_value("subtitle_position_select", defaults["subtitle_position"])
    _set_stable_widget_value(
        "subtitle_display_mode_select", defaults["subtitle_display_mode"]
    )
    _set_stable_widget_value(
        "subtitle_animation_select", defaults["subtitle_animation"]
    )
    st.session_state["custom_position_input"] = str(defaults["custom_position"])
    st.session_state["font_color_picker"] = defaults["text_fore_color"]
    st.session_state["font_size_slider"] = defaults["font_size"]
    st.session_state["stroke_color_picker"] = defaults["stroke_color"]
    st.session_state["stroke_width_slider"] = defaults["stroke_width"]
    st.session_state["subtitle_background_enabled_checkbox"] = defaults[
        "subtitle_background_enabled"
    ]
    st.session_state["subtitle_background_color_picker"] = defaults[
        "subtitle_background_color"
    ]
    st.session_state["rounded_subtitle_background_checkbox"] = defaults[
        "rounded_subtitle_background"
    ]

    # 同步会持久化的 UI 选项，确保恢复后刷新页面仍保持默认设置。
    for key in (
        "subtitle_enabled",
        "font_name",
        "subtitle_position",
        "subtitle_display_mode",
        "subtitle_animation",
        "custom_position",
        "text_fore_color",
        "font_size",
        "stroke_color",
        "stroke_width",
        "subtitle_background_enabled",
        "subtitle_background_color",
        "rounded_subtitle_background",
    ):
        if key in defaults:
            _set_runtime_config("ui", key, defaults[key])

def render_subtitle_settings(panel, params, *, tr, font_dir):
    """渲染字幕设置并更新生成参数。"""
    with panel:
        with st.container(border=True, key="studio_panel_subtitle"):
            render_studio_panel_header(tr("Subtitle Settings"), step="TYPE 04", icon="subtitle")
            st.session_state.setdefault(
                "subtitle_enabled_checkbox",
                _saved_ui_bool(
                    "subtitle_enabled",
                    DEFAULT_SUBTITLE_SETTINGS["subtitle_enabled"],
                ),
            )
            params.subtitle_enabled = st.checkbox(
                tr("Enable Subtitles"),
                key="subtitle_enabled_checkbox",
            )
            _set_runtime_config("ui", "subtitle_enabled", params.subtitle_enabled)
            subtitle_settings_disabled = not params.subtitle_enabled
            font_names, font_labels = font_choices(
                font_dir, get_all_fonts(font_dir), st.session_state["ui_language"],
                disambiguate=False,
            )
            default_font = DEFAULT_SUBTITLE_SETTINGS["font_name"]
            saved_font_name = config.ui.get("font_name") or default_font
            video_language = str(getattr(params, "video_language", "") or "").strip()
            last_subtitle_lang = str(st.session_state.get("_last_subtitle_video_language", "") or "")
            auto_indic_font = st.session_state.get("_auto_selected_indic_font")
            preferred_indic = preferred_font_for_language(video_language, font_names)
            is_indic_lang = video_language.lower().replace("_", "-").startswith(("bn", "hi"))
            other_indic_fonts = {
                font
                for lang_code in _INDIC_FONT_CANDIDATES
                if (font := preferred_font_for_language(lang_code, font_names))
                and font != preferred_indic
            }
            font_widget_key = localized_widget_key("font_name_select")
            current_widget_font = st.session_state.get(font_widget_key, saved_font_name)
            if is_indic_lang:
                if preferred_indic is None:
                    st.warning(tr("Indic Subtitle Font Missing"))
                elif (
                    last_subtitle_lang != video_language
                    or current_widget_font in _NON_INDIC_DEFAULT_FONTS
                    or current_widget_font in other_indic_fonts
                ):
                    saved_font_name = preferred_indic
                    _set_stable_widget_value("font_name_select", preferred_indic)
                    _set_runtime_config("ui", "font_name", preferred_indic)
                    st.session_state["_auto_selected_indic_font"] = preferred_indic
            elif (
                last_subtitle_lang.lower().replace("_", "-").startswith(("bn", "hi"))
                and auto_indic_font
                and current_widget_font == auto_indic_font
                and default_font in font_names
            ):
                saved_font_name = default_font
                _set_stable_widget_value("font_name_select", default_font)
                _set_runtime_config("ui", "font_name", default_font)
                st.session_state.pop("_auto_selected_indic_font", None)
            st.session_state["_last_subtitle_video_language"] = video_language
            if font_names:
                fallback_font = default_font if default_font in font_names else min(font_names)
                params.font_name = grouped_selectbox(
                    tr("Font"),
                    groups=[("", font_names)],
                    default_value=saved_font_name if saved_font_name in font_names else fallback_font,
                    key=localized_widget_key("font_name_select"),
                    format_func=font_labels.__getitem__,
                    option_descriptions={
                        font_id: font_id for font_id in font_names
                        if font_labels[font_id] != font_id
                    },
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "font_name", params.font_name)
            else:
                # A missing font directory must not break the settings page or
                # erase the saved choice when the user restores the files.
                params.font_name = saved_font_name
                st.selectbox(tr("Font"), options=[], disabled=True)

            subtitle_positions = [
                (tr("Top"), "top"),
                (tr("Center"), "center"),
                (tr("Bottom"), "bottom"),
                (tr("2/3 from Bottom"), "two_thirds_bottom"),
                (tr("Custom"), "custom"),
            ]
            saved_subtitle_position = config.ui.get(
                "subtitle_position", DEFAULT_SUBTITLE_SETTINGS["subtitle_position"]
            )
            saved_position_index = 2
            for i, (_, pos_value) in enumerate(subtitle_positions):
                if pos_value == saved_subtitle_position:
                    saved_position_index = i
                    break
            selected_subtitle_position = stable_selectbox(
                tr("Position"),
                options=[value for _, value in subtitle_positions],
                default_value=subtitle_positions[saved_position_index][1],
                key="subtitle_position_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in subtitle_positions
                ).get(value, value),
                disabled=subtitle_settings_disabled,
            )
            params.subtitle_position = selected_subtitle_position
            _set_runtime_config("ui", "subtitle_position", params.subtitle_position)

            # Subtitle Display Mode (Sentence vs Single Word)
            subtitle_display_modes = [
                (tr("Sentence by Sentence"), "sentence"),
                (tr("Single Word (Word by Word)"), "word_by_word"),
            ]
            saved_display_mode = config.ui.get(
                "subtitle_display_mode",
                DEFAULT_SUBTITLE_SETTINGS["subtitle_display_mode"],
            )
            saved_mode_idx = 0
            for i, (_, mode_val) in enumerate(subtitle_display_modes):
                if mode_val == saved_display_mode:
                    saved_mode_idx = i
                    break
            selected_display_mode = stable_selectbox(
                tr("Display Mode"),
                options=[val for _, val in subtitle_display_modes],
                default_value=subtitle_display_modes[saved_mode_idx][1],
                key="subtitle_display_mode_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in subtitle_display_modes
                ).get(value, value),
                help=tr("Word-by-word Timing Help"),
                disabled=subtitle_settings_disabled,
            )
            params.subtitle_display_mode = selected_display_mode
            _set_runtime_config(
                "ui", "subtitle_display_mode", params.subtitle_display_mode
            )

            # Subtitle Animation (None vs Pop Spring)
            subtitle_animations = [
                (tr("None (Animation)"), "none"),
                (tr("Pop Up (Spring)"), "pop_spring"),
            ]
            saved_anim = config.ui.get(
                "subtitle_animation",
                DEFAULT_SUBTITLE_SETTINGS["subtitle_animation"],
            )
            saved_anim_idx = 0
            for i, (_, anim_val) in enumerate(subtitle_animations):
                if anim_val == saved_anim:
                    saved_anim_idx = i
                    break
            selected_anim = stable_selectbox(
                tr("Subtitle Animation"),
                options=[val for _, val in subtitle_animations],
                default_value=subtitle_animations[saved_anim_idx][1],
                key="subtitle_animation_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in subtitle_animations
                ).get(value, value),
                disabled=subtitle_settings_disabled,
            )
            params.subtitle_animation = selected_anim
            _set_runtime_config(
                "ui", "subtitle_animation", params.subtitle_animation
            )

            if params.subtitle_position == "custom":
                saved_custom_position = config.ui.get(
                    "custom_position", DEFAULT_SUBTITLE_SETTINGS["custom_position"]
                )
                st.session_state.setdefault(
                    "custom_position_input", str(saved_custom_position)
                )
                custom_position = st.text_input(
                    tr("Custom Position (% from top)"),
                    key="custom_position_input",
                    disabled=subtitle_settings_disabled,
                )
                try:
                    params.custom_position = float(custom_position)
                    if params.custom_position < 0 or params.custom_position > 100:
                        st.error(tr("Please enter a value between 0 and 100"))
                    else:
                        _set_runtime_config(
                            "ui", "custom_position", params.custom_position
                        )
                except ValueError:
                    st.error(tr("Please enter a valid number"))

            # 非中文语言的颜色标签通常比中文更长。为颜色选择器保留适当宽度，
            # 避免标签换行，同时仍给字号滑块保留足够的可操作空间。
            font_cols = st.columns([0.42, 0.58])
            with font_cols[0]:
                saved_text_fore_color = config.ui.get(
                    "text_fore_color", DEFAULT_SUBTITLE_SETTINGS["text_fore_color"]
                )
                st.session_state.setdefault("font_color_picker", saved_text_fore_color)
                params.text_fore_color = st.color_picker(
                    tr("Font Color"),
                    key="font_color_picker",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "text_fore_color", params.text_fore_color)

            with font_cols[1]:
                saved_font_size = config.ui.get(
                    "font_size", DEFAULT_SUBTITLE_SETTINGS["font_size"]
                )
                st.session_state.setdefault("font_size_slider", saved_font_size)
                params.font_size = st.slider(
                    tr("Font Size"),
                    30,
                    100,
                    key="font_size_slider",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "font_size", params.font_size)

            stroke_cols = st.columns([0.42, 0.58])
            with stroke_cols[0]:
                st.session_state.setdefault(
                    "stroke_color_picker",
                    _saved_ui_color(
                        "stroke_color", DEFAULT_SUBTITLE_SETTINGS["stroke_color"]
                    ),
                )
                params.stroke_color = st.color_picker(
                    tr("Stroke Color"),
                    key="stroke_color_picker",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "stroke_color", params.stroke_color)
            with stroke_cols[1]:
                st.session_state.setdefault(
                    "stroke_width_slider",
                    _saved_ui_number(
                        "stroke_width",
                        DEFAULT_SUBTITLE_SETTINGS["stroke_width"],
                        0.0,
                        10.0,
                    ),
                )
                params.stroke_width = st.slider(
                    tr("Stroke Width"),
                    0.0,
                    10.0,
                    key="stroke_width_slider",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "stroke_width", params.stroke_width)

            # 背景开关的本地化名称普遍比颜色标签更长，因此让开关占据略多空间。
            subtitle_bg_cols = st.columns([0.55, 0.45])
            saved_subtitle_background_enabled = config.ui.get(
                "subtitle_background_enabled",
                DEFAULT_SUBTITLE_SETTINGS["subtitle_background_enabled"],
            )
            st.session_state.setdefault(
                "subtitle_background_enabled_checkbox",
                saved_subtitle_background_enabled,
            )
            with subtitle_bg_cols[0]:
                subtitle_background_enabled = st.checkbox(
                    tr("Enable Subtitle Background"),
                    key="subtitle_background_enabled_checkbox",
                    disabled=subtitle_settings_disabled,
                )
            _set_runtime_config(
                "ui",
                "subtitle_background_enabled",
                subtitle_background_enabled,
            )

            # 背景颜色和圆角样式都从属于字幕背景开关。子控件始终保留在页面中，
            # 父开关关闭时统一禁用，避免一个控件消失而另一个控件禁用造成布局跳动。
            # 颜色值仍保存在 UI 配置中，重新启用背景后可以恢复用户之前的选择；
            # 传给生成服务的参数则设为 False，确保关闭状态不会实际渲染背景。
            saved_subtitle_background_color = config.ui.get(
                "subtitle_background_color",
                DEFAULT_SUBTITLE_SETTINGS["subtitle_background_color"],
            )
            st.session_state.setdefault(
                "subtitle_background_color_picker",
                saved_subtitle_background_color,
            )
            with subtitle_bg_cols[1]:
                selected_subtitle_background_color = st.color_picker(
                    tr("Subtitle Background Color"),
                    key="subtitle_background_color_picker",
                    disabled=subtitle_settings_disabled
                    or not subtitle_background_enabled,
                )
            _set_runtime_config(
                "ui",
                "subtitle_background_color",
                selected_subtitle_background_color,
            )
            params.text_background_color = (
                selected_subtitle_background_color
                if subtitle_background_enabled
                else False
            )

            saved_rounded_subtitle_background = config.ui.get(
                "rounded_subtitle_background",
                DEFAULT_SUBTITLE_SETTINGS["rounded_subtitle_background"],
            )
            # 背景关闭时，圆角背景没有可渲染的底色。这里禁用控件但保留原配置，
            # 用户下次重新开启字幕背景后，可以继续使用之前保存的圆角偏好。
            rounded_background_disabled = (
                subtitle_settings_disabled or not subtitle_background_enabled
            )
            st.session_state.setdefault(
                "rounded_subtitle_background_checkbox",
                saved_rounded_subtitle_background,
            )
            selected_rounded_subtitle_background = st.checkbox(
                tr("Rounded Subtitle Background"),
                help=tr("Rounded Subtitle Background Help"),
                disabled=rounded_background_disabled,
                key="rounded_subtitle_background_checkbox",
            )
            params.rounded_subtitle_background = (
                selected_rounded_subtitle_background
                if subtitle_background_enabled
                else False
            )
            if not subtitle_settings_disabled and subtitle_background_enabled:
                _set_runtime_config(
                    "ui",
                    "rounded_subtitle_background",
                    selected_rounded_subtitle_background,
                )

            if video.subtitle_colors_are_indistinguishable(params):
                # 同色配置仍然是合法的用户选择，因此只在字幕设置区域就近提示，
                # 不阻止生成。用户可以根据实际视觉需求决定是否继续。
                st.warning(tr("Subtitle Colors Are Indistinguishable"))

            subtitle_preview_text = params.video_script or params.video_subject
            selected_font_path = os.path.join(font_dir, params.font_name)
            if (
                params.subtitle_enabled
                and font_names
                and subtitle_preview_text
                and not video.subtitle_font_supports_text(
                    selected_font_path, subtitle_preview_text
                )
            ):
                st.warning(tr("Subtitle Font Does Not Support Text"))

            _render_subtitle_specimen_preview(params)

            if st.button(
                tr("Restore Default Subtitle Settings"),
                key="restore_default_subtitle_settings",
                icon=":material/restart_alt:",
                on_click=reset_subtitle_settings,
                use_container_width=True,
            ):
                st.toast(tr("Default Subtitle Settings Restored"))
