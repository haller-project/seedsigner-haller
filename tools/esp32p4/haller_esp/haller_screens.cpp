// Screens of the reading of a handwritten seed (haller_screens.h), in the style of seedsigner-lvgl-screens: the
// standard scaffold (top nav, body, bottom-pinned buttons), its navigation and its constants. Texts, icons and
// colors come from the application in the cfg.

#include "haller_screens.h"

#include "esp_heap_caps.h"
#include "esp_lvgl_port.h"
#include "gui_constants.h"
#include "navigation.h"
#include "screen_helpers.h"
#include "screen_scaffold.h"
#include "seedsigner.h"

#include "lvgl.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

// ---------------------------------------------------------------- shared pieces

std::string cfg_string(const json &cfg, const char *key)
{
    return cfg.contains(key) && cfg[key].is_string() ? cfg[key].get<std::string>() : std::string();
}

uint32_t cfg_color(const json &cfg, const char *key, uint32_t fallback)
{
    const std::string s = cfg_string(cfg, key);
    return s.empty() ? fallback : parse_hex_color(s);
}

// "{}" of a translated text replaced by a number
std::string with_number(const std::string &text, int n)
{
    std::string out = text;
    const size_t at = out.find("{}");
    if (at != std::string::npos)
        out.replace(at, 2, std::to_string(n));
    return out;
}

lv_obj_t *plain_label(lv_obj_t *parent, const lv_font_t *font, uint32_t color)
{
    lv_obj_t *label = lv_label_create(parent);
    lv_label_set_text(label, "");
    lv_obj_set_style_text_font(label, font, LV_PART_MAIN);
    lv_obj_set_style_text_color(label, lv_color_hex(color), LV_PART_MAIN);
    return label;
}

// A gray image shown in RGB565, `dw` x `dh`, sampled from `gray` (`w` x `h`) by bilinear interpolation. The pixels
// belong to the image widget: freed with it.
struct gray_image {
    lv_image_dsc_t dsc;
    uint16_t *pixels;
};

void free_gray_image(lv_event_t *e)
{
    gray_image *g = (gray_image *)lv_event_get_user_data(e);
    if (g) {
        heap_caps_free(g->pixels);
        lv_free(g);
    }
}

lv_obj_t *make_gray_image(lv_obj_t *parent, const uint8_t *gray, int w, int h, int dw, int dh)
{
    gray_image *g = (gray_image *)lv_malloc(sizeof(gray_image));
    uint16_t *px = (uint16_t *)heap_caps_malloc((size_t)dw * dh * 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!g || !px) {
        lv_free(g);
        heap_caps_free(px);
        return NULL;
    }
    for (int y = 0; y < dh; y++) {
        const float sy = ((float)y + 0.5f) * h / dh - 0.5f;
        const int y0 = sy < 0 ? 0 : (int)sy, y1 = y0 + 1 < h ? y0 + 1 : h - 1;
        const float fy = sy < 0 ? 0 : sy - y0;
        for (int x = 0; x < dw; x++) {
            const float sx = ((float)x + 0.5f) * w / dw - 0.5f;
            const int x0 = sx < 0 ? 0 : (int)sx, x1 = x0 + 1 < w ? x0 + 1 : w - 1;
            const float fx = sx < 0 ? 0 : sx - x0;
            const float top = gray[y0 * w + x0] * (1 - fx) + gray[y0 * w + x1] * fx;
            const float bottom = gray[y1 * w + x0] * (1 - fx) + gray[y1 * w + x1] * fx;
            const unsigned v = (unsigned)(top * (1 - fy) + bottom * fy + 0.5f);
            px[y * dw + x] = (uint16_t)(((v >> 3) << 11) | ((v >> 2) << 5) | (v >> 3));
        }
    }
    lv_memzero(g, sizeof *g);
    g->pixels = px;
    g->dsc.header.magic = LV_IMAGE_HEADER_MAGIC;
    g->dsc.header.cf = LV_COLOR_FORMAT_RGB565;
    g->dsc.header.w = (uint32_t)dw;
    g->dsc.header.h = (uint32_t)dh;
    g->dsc.header.stride = (uint32_t)(dw * 2);
    g->dsc.data_size = (uint32_t)(dw * dh * 2);
    g->dsc.data = (const uint8_t *)px;
    lv_obj_t *image = lv_image_create(parent);
    lv_image_set_src(image, &g->dsc);
    lv_obj_add_event_cb(image, free_gray_image, LV_EVENT_DELETE, g);
    return image;
}

// the largest size of a w x h image within max_w x max_h, aspect kept
void fit(int w, int h, int max_w, int max_h, int *dw, int *dh)
{
    float s = (float)max_w / w;
    if (h * s > max_h)
        s = (float)max_h / h;
    *dw = w * s < 1 ? 1 : (int)(w * s);
    *dh = h * s < 1 ? 1 : (int)(h * s);
}

// ---------------------------------------------------------------- reading screen

#define TRAIL_MAX 24

struct reading_state {
    lv_obj_t *screen, *area, *photo, *word_number, *word_text, *context, *step, *bar;
    lv_obj_t *outline, *trail[TRAIL_MAX];
    lv_point_precise_t outline_points[5], trail_points[TRAIL_MAX][5];
    int trail_count, trail_key_document, trail_key_stage;
    float scale;                         // photo pixels to thumbnail pixels
    int photo_width, photo_height;
    std::vector<std::string> stages;     // text of each haller_stage
    std::vector<std::string> attempts;   // text of each attempt kind ("{}": its number)
    std::string card12, card24, list;    // the document found ("{}": its count)
    int attempt, tries, try_number[3];
    float fraction;
    uint32_t outline_color, trail_color;
};

reading_state *R;   // the reading screen shown, or NULL

void reading_deleted(lv_event_t *e)
{
    reading_state *s = (reading_state *)lv_event_get_user_data(e);
    if (R == s)
        R = NULL;
    delete s;
}

lv_obj_t *make_line(lv_obj_t *parent, uint32_t color, int width)
{
    lv_obj_t *line = lv_line_create(parent);
    lv_obj_set_style_line_color(line, lv_color_hex(color), LV_PART_MAIN);
    lv_obj_set_style_line_width(line, width, LV_PART_MAIN);
    lv_obj_set_style_line_rounded(line, true, LV_PART_MAIN);
    lv_obj_add_flag(line, LV_OBJ_FLAG_HIDDEN);
    return line;
}

// a quad of the photo onto the thumbnail, as a closed line
void set_quad(lv_obj_t *line, lv_point_precise_t *pts, const haller_point *q, float scale)
{
    for (int i = 0; i < 5; i++) {
        pts[i].x = (lv_value_precise_t)(q[i % 4].x * scale);
        pts[i].y = (lv_value_precise_t)(q[i % 4].y * scale);
    }
    lv_line_set_points(line, pts, 5);
    lv_obj_remove_flag(line, LV_OBJ_FLAG_HIDDEN);
}

}  // namespace


void haller_reading_screen(void *ctx_json)
{
    json cfg;
    parse_screen_json_ctx((const char *)ctx_json, cfg);
    ensure_top_nav_structure(cfg, /*default_show_back_button=*/false, /*default_show_power_button=*/false);
    require_top_nav_title(cfg, "haller_reading_screen");
    if (!cfg.contains("allow_screensaver"))
        cfg["allow_screensaver"] = false;

    reading_state *s = new reading_state();
    if (cfg.contains("stages") && cfg["stages"].is_array())
        for (auto &t : cfg["stages"])
            s->stages.push_back(t.is_string() ? t.get<std::string>() : std::string());
    if (cfg.contains("attempts") && cfg["attempts"].is_array())
        for (auto &t : cfg["attempts"])
            s->attempts.push_back(t.is_string() ? t.get<std::string>() : std::string());
    s->card12 = cfg_string(cfg, "card12");
    s->card24 = cfg_string(cfg, "card24");
    s->list = cfg_string(cfg, "list");
    s->outline_color = cfg_color(cfg, "outline_color", ACCENT_COLOR);
    s->trail_color = cfg_color(cfg, "trail_color", 0x6e4a14);
    s->attempt = 1;
    s->tries = 1;
    s->trail_key_document = s->trail_key_stage = -1;

    screen_scaffold_t screen = create_top_nav_screen_scaffold(cfg, /*scrollable=*/false);
    s->screen = screen.screen;
    lv_obj_add_event_cb(screen.screen, reading_deleted, LV_EVENT_DELETE, s);
    lv_obj_t *body = screen.body;
    lv_obj_update_layout(screen.screen);
    const int32_t width = lv_obj_get_content_width(body), height = lv_obj_get_content_height(body);

    // bottom: the bar, the step, the document; above them the photo (left) and the word read (right)
    const int32_t bar_h = LIST_ITEM_PADDING > 4 ? LIST_ITEM_PADDING : 4;
    s->bar = lv_bar_create(body);
    lv_obj_set_size(s->bar, width, bar_h);
    lv_obj_align(s->bar, LV_ALIGN_BOTTOM_MID, 0, 0);
    lv_bar_set_range(s->bar, 0, 1000);
    lv_obj_set_style_bg_color(s->bar, lv_color_hex(INACTIVE_COLOR), LV_PART_MAIN);
    lv_obj_set_style_bg_opa(s->bar, LV_OPA_COVER, LV_PART_MAIN);
    lv_obj_set_style_bg_color(s->bar, lv_color_hex(ACCENT_COLOR), LV_PART_INDICATOR);

    s->step = plain_label(body, &BODY_FONT, BODY_FONT_COLOR);
    lv_obj_align_to(s->step, s->bar, LV_ALIGN_OUT_TOP_LEFT, 0, -LIST_ITEM_PADDING);
    s->context = plain_label(body, &BODY_FONT, LABEL_FONT_COLOR);
    lv_obj_align_to(s->context, s->step, LV_ALIGN_OUT_TOP_LEFT, 0, -LIST_ITEM_PADDING / 2);
    lv_obj_update_layout(screen.screen);
    const int32_t area_h = lv_obj_get_y(s->context) - COMPONENT_PADDING;

    // the photo: a portrait thumbnail at the left of the area (its pixels come with haller_reading_photo)
    s->area = lv_obj_create(body);
    lv_obj_remove_style_all(s->area);
    lv_obj_set_size(s->area, area_h * 3 / 4, area_h);
    lv_obj_align(s->area, LV_ALIGN_TOP_LEFT, 0, 0);
    lv_obj_remove_flag(s->area, LV_OBJ_FLAG_SCROLLABLE);

    s->word_number = plain_label(body, &BODY_FONT, LABEL_FONT_COLOR);
    lv_obj_align_to(s->word_number, s->area, LV_ALIGN_OUT_RIGHT_MID, EDGE_PADDING, -height / 10);
    s->word_text = plain_label(body, &CANDIDATE_FONT, BODY_FONT_COLOR);
    lv_obj_align_to(s->word_text, s->word_number, LV_ALIGN_OUT_BOTTOM_LEFT, 0, LIST_ITEM_PADDING);

    if (R)   // a reading screen left without being deleted cannot happen (one root at a time); keep one owner
        R = NULL;
    R = s;
    bind_screen_navigation(cfg, screen, NULL, 0, NAV_BODY_VERTICAL, NAV_INDEX_NONE);
    load_screen_and_cleanup_previous(screen.screen);
}


void haller_reading_photo(const uint8_t *gray, int width, int height)
{
    if (!lvgl_port_lock(0))
        return;
    reading_state *s = R;
    if (s && gray && !s->photo) {
        int dw, dh;
        fit(width, height, lv_obj_get_width(s->area), lv_obj_get_height(s->area), &dw, &dh);
        lv_obj_set_size(s->area, dw, dh);
        s->photo = make_gray_image(s->area, gray, width, height, dw, dh);
        s->photo_width = width;
        s->photo_height = height;
        s->scale = (float)dw / width;
        for (int i = 0; i < TRAIL_MAX; i++)
            s->trail[i] = make_line(s->area, s->trail_color, 2);
        s->outline = make_line(s->area, s->outline_color, 3);
        lv_obj_align_to(s->word_number, s->area, LV_ALIGN_OUT_RIGHT_MID, EDGE_PADDING, -dh / 10);
        lv_obj_align_to(s->word_text, s->word_number, LV_ALIGN_OUT_BOTTOM_LEFT, 0, LIST_ITEM_PADDING);
    }
    lvgl_port_unlock();
}


void haller_reading_progress(const haller_progress *p, const char *word_text)
{
    if (!p || !lvgl_port_lock(0))
        return;
    reading_state *s = R;
    if (s) {
        // first line: a hypothesis tried again ("Try 2: as a list"), else the document found
        if (p->attempt != s->attempt) {
            s->attempt = p->attempt;
            for (int i = 0; i < TRAIL_MAX; i++)
                lv_obj_add_flag(s->trail[i], LV_OBJ_FLAG_HIDDEN);
            s->trail_count = 0;
            if (s->outline)
                lv_obj_add_flag(s->outline, LV_OBJ_FLAG_HIDDEN);
            lv_label_set_text(s->word_number, "");
            lv_label_set_text(s->word_text, "");
        }
        const int kind = p->attempt_kind >= 0 && p->attempt_kind < 3 ? p->attempt_kind : 0;
        if (kind > 0 && kind < (int)s->attempts.size()) {
            if (!s->try_number[kind])
                s->try_number[kind] = ++s->tries;
            lv_label_set_text(s->context, with_number(s->attempts[kind], s->try_number[kind]).c_str());
        } else if (p->document >= 0) {
            const std::string &t = p->document_kind == 2 ? s->list : p->document_kind == 1 ? s->card24 : s->card12;
            lv_label_set_text(s->context, with_number(t, p->document_count).c_str());
        }
        // second line: the step and its counter
        std::string step = p->stage >= 0 && p->stage < (int)s->stages.size() ? s->stages[p->stage] : std::string();
        if (p->done >= 0) {
            char counter[24];
            if (p->total > 0)
                snprintf(counter, sizeof counter, "  %d/%d", p->done, p->total);
            else
                snprintf(counter, sizeof counter, "  %d", p->done);
            step += counter;
        }
        lv_label_set_text(s->step, step.c_str());
        // the word read, outlined on the photo; the words before it in the same stage stay outlined, dimmer
        if (p->word >= 0 && s->outline) {
            if (p->document != s->trail_key_document || (int)p->stage != s->trail_key_stage) {
                for (int i = 0; i < TRAIL_MAX; i++)
                    lv_obj_add_flag(s->trail[i], LV_OBJ_FLAG_HIDDEN);
                s->trail_count = 0;
                s->trail_key_document = p->document;
                s->trail_key_stage = (int)p->stage;
            }
            if (s->trail_count < TRAIL_MAX) {
                set_quad(s->trail[s->trail_count], s->trail_points[s->trail_count], p->word_outline, s->scale);
                s->trail_count++;
            }
            set_quad(s->outline, s->outline_points, p->word_outline, s->scale);
            char number[16];
            snprintf(number, sizeof number, "%d.", p->word + 1);
            lv_label_set_text(s->word_number, number);
            lv_label_set_text(s->word_text, word_text ? word_text : "");
        }
        // the bar never goes back
        if (p->fraction > s->fraction)
            s->fraction = p->fraction;
        lv_bar_set_value(s->bar, (int32_t)(s->fraction * 1000), LV_ANIM_OFF);
    }
    lvgl_port_unlock();
}


// ---------------------------------------------------------------- result of the reading

// cfg (besides the scaffold's top_nav, button_list, initial_selected_index):
//   checks: [{icon, color, label, value}]   one row per check: a glyph of the icon font in its color, the name of
//                                            the check, its value at the right
//   note, note_color                        the line of the state, in its color (optional)
void haller_checks_screen(void *ctx_json)
{
    json cfg;
    parse_screen_json_ctx((const char *)ctx_json, cfg);
    ensure_top_nav_structure(cfg, /*default_show_back_button=*/false, /*default_show_power_button=*/false);
    require_top_nav_title(cfg, "haller_checks_screen");
    cfg["is_bottom_list"] = true;

    screen_scaffold_t screen = create_top_nav_screen_scaffold(cfg, /*scrollable=*/true);
    lv_obj_t *upper = screen.upper_body;
    lv_obj_set_flex_flow(upper, LV_FLEX_FLOW_COLUMN);
    lv_obj_set_style_pad_row(upper, LIST_ITEM_PADDING, LV_PART_MAIN);
    const int32_t width = lv_obj_get_content_width(screen.body);

    if (cfg.contains("checks") && cfg["checks"].is_array()) {
        for (auto &c : cfg["checks"]) {
            lv_obj_t *row = lv_obj_create(upper);
            lv_obj_remove_style_all(row);
            lv_obj_set_size(row, width, LV_SIZE_CONTENT);
            lv_obj_set_flex_flow(row, LV_FLEX_FLOW_ROW);
            lv_obj_set_flex_align(row, LV_FLEX_ALIGN_START, LV_FLEX_ALIGN_CENTER, LV_FLEX_ALIGN_CENTER);
            lv_obj_set_style_pad_column(row, COMPONENT_PADDING, LV_PART_MAIN);
            lv_obj_t *icon = plain_label(row, &ICON_FONT__SEEDSIGNER, cfg_color(c, "color", BODY_FONT_COLOR));
            lv_label_set_text(icon, cfg_string(c, "icon").c_str());
            lv_obj_set_width(icon, ICON_FONT_SIZE + COMPONENT_PADDING);
            lv_obj_set_style_text_align(icon, LV_TEXT_ALIGN_CENTER, LV_PART_MAIN);
            lv_obj_t *label = plain_label(row, &BODY_FONT, BODY_FONT_COLOR);
            lv_label_set_text(label, cfg_string(c, "label").c_str());
            lv_obj_set_flex_grow(label, 1);
            lv_obj_t *value = plain_label(row, &BODY_FONT, LABEL_FONT_COLOR);
            lv_label_set_text(value, cfg_string(c, "value").c_str());
        }
    }
    const std::string note = cfg_string(cfg, "note");
    if (!note.empty()) {
        lv_obj_t *label = plain_label(upper, &BODY_FONT, cfg_color(cfg, "note_color", BODY_FONT_COLOR));
        lv_label_set_long_mode(label, LV_LABEL_LONG_WRAP);
        lv_obj_set_width(label, width);
        lv_label_set_text(label, note.c_str());
        apply_body_tight_line_spacing(label);
    }

    bind_screen_navigation(cfg, screen, /*default_initial_index=*/0);
    load_screen_and_cleanup_previous(screen.screen);
}


// ---------------------------------------------------------------- one word to check

namespace {
uint8_t *word_crop;          // the crop of the next haller_word_screen (gray), or NULL
int word_crop_w, word_crop_h;
}

int haller_word_screen_image(const uint8_t *gray, int width, int height)
{
    heap_caps_free(word_crop);
    word_crop = NULL;
    if (!gray || width <= 0 || height <= 0)
        return 0;
    word_crop = (uint8_t *)heap_caps_malloc((size_t)width * height, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!word_crop)
        return -1;
    memcpy(word_crop, gray, (size_t)width * height);
    word_crop_w = width;
    word_crop_h = height;
    return 0;
}

// one pulse of a button to ACCENT_COLOR and back (the color of a button pressed), to show which one confirms
void pulse_exec(void *obj, int32_t v)
{
    const lv_color_t rest = lv_color_hex(BUTTON_BACKGROUND_COLOR), accent = lv_color_hex(ACCENT_COLOR);
    const int32_t mix = v <= 255 ? v : 510 - v;   // up then down
    lv_obj_set_style_bg_color((lv_obj_t *)obj, lv_color_mix(accent, rest, (uint8_t)mix), LV_PART_MAIN);
}

void pulse_end(lv_anim_t *a)
{
    lv_obj_set_style_bg_color((lv_obj_t *)a->var, lv_color_hex(BUTTON_BACKGROUND_COLOR), LV_PART_MAIN);
}

void pulse_button(lv_obj_t *button)
{
    lv_anim_t a;
    lv_anim_init(&a);
    lv_anim_set_var(&a, button);
    lv_anim_set_exec_cb(&a, pulse_exec);
    lv_anim_set_values(&a, 0, 510);
    lv_anim_set_duration(&a, 900);
    lv_anim_set_delay(&a, 400);
    lv_anim_set_path_cb(&a, lv_anim_path_ease_in_out);
    lv_anim_set_completed_cb(&a, pulse_end);
    lv_anim_start(&a);
}

// cfg (besides the scaffold's top_nav, button_list, initial_selected_index):
//   note                          a line below the crop, in gray (optional)
//   pulse_index                   a button pulsed once to ACCENT_COLOR, to show the one that confirms (optional)
//   (a word to check with care is marked by the icon of the top nav: top_nav.icon, top_nav.icon_color)
//   image_height                  the largest height of the crop on screen (px; default: a third of the display),
//                                 lowered so that the screen does not scroll
void haller_word_screen(void *ctx_json)
{
    json cfg;
    parse_screen_json_ctx((const char *)ctx_json, cfg);
    ensure_top_nav_structure(cfg, /*default_show_back_button=*/true, /*default_show_power_button=*/false);
    require_top_nav_title(cfg, "haller_word_screen");
    cfg["is_bottom_list"] = true;

    screen_scaffold_t screen = create_top_nav_screen_scaffold(cfg, /*scrollable=*/true);
    lv_obj_t *upper = screen.upper_body;
    lv_obj_set_flex_flow(upper, LV_FLEX_FLOW_COLUMN);
    lv_obj_set_flex_align(upper, LV_FLEX_ALIGN_START, LV_FLEX_ALIGN_CENTER, LV_FLEX_ALIGN_CENTER);
    lv_obj_set_style_pad_row(upper, LIST_ITEM_PADDING, LV_PART_MAIN);
    const int32_t width = lv_obj_get_content_width(screen.body);

    // the crop: as wide as the body, then lowered by what the screen overflows, so that every button stays on screen
    lv_obj_t *crop = NULL;
    int crop_w = 0, crop_h = 0;
    if (word_crop) {
        const int max_h = cfg.contains("image_height") && cfg["image_height"].is_number_integer()
                              ? cfg["image_height"].get<int>() : lv_display_get_vertical_resolution(NULL) / 3;
        fit(word_crop_w, word_crop_h, width, max_h, &crop_w, &crop_h);
        crop = make_gray_image(upper, word_crop, word_crop_w, word_crop_h, crop_w, crop_h);
    }
    const std::string note = cfg_string(cfg, "note");
    if (!note.empty())
        lv_label_set_text(plain_label(upper, &BODY_FONT, LABEL_FONT_COLOR), note.c_str());
    if (crop) {
        lv_obj_update_layout(screen.screen);
        // the last button must end EDGE_PADDING above the bottom of the display, as on a screen that fits
        int32_t over = 0;
        if (screen.button_list_count) {
            lv_area_t last;
            lv_obj_get_coords(screen.button_list[screen.button_list_count - 1], &last);
            over = last.y2 + 1 + EDGE_PADDING - lv_display_get_vertical_resolution(NULL);
        }
        const int min_h = lv_font_get_line_height(&BODY_FONT);
        if (over > 0 && crop_h - over >= min_h) {
            int w, h;
            fit(word_crop_w, word_crop_h, width, crop_h - over, &w, &h);
            const uint32_t at = lv_obj_get_index(crop);
            lv_obj_delete(crop);
            crop = make_gray_image(upper, word_crop, word_crop_w, word_crop_h, w, h);
            if (crop)
                lv_obj_move_to_index(crop, (int32_t)at);
        }
    }
    heap_caps_free(word_crop);   // copied into the image
    word_crop = NULL;

    bind_screen_navigation(cfg, screen, /*default_initial_index=*/0);
    if (cfg.contains("pulse_index") && cfg["pulse_index"].is_number_integer()) {
        const int i = cfg["pulse_index"].get<int>();
        if (i >= 0 && (size_t)i < screen.button_list_count)
            pulse_button(screen.button_list[i]);
    }
    load_screen_and_cleanup_previous(screen.screen);
}


// ---------------------------------------------------------------- the Word Check Code of a seed

// cfg (besides the scaffold's top_nav, button_list, initial_selected_index):
//   code      the Word Check Code ("RGN KXR"), in large fixed-width capitals in ACCENT_COLOR, as on the Pi
//   text      what the code brings, below it, centered
//   warning   a warning below the text, in WARNING_COLOR (optional)
// The only fixed-width fonts of the display profile are the 24 px (base) keyboard font and the 22 px candidate font:
// the code is drawn in the keyboard font scaled to CODE_FONT_SIZE, the size of the code on the Pi (240 px base), then
// scaled down, not below the keyboard font, as far as needed for the button to stay on screen (with a warning).
namespace {
constexpr int CODE_FONT_SIZE = 44;
constexpr int KEYBOARD_FONT_BASE_SIZE = 24;
}

void haller_code_screen(void *ctx_json)
{
    json cfg;
    parse_screen_json_ctx((const char *)ctx_json, cfg);
    ensure_top_nav_structure(cfg, /*default_show_back_button=*/false, /*default_show_power_button=*/false);
    require_top_nav_title(cfg, "haller_code_screen");
    cfg["is_bottom_list"] = true;

    screen_scaffold_t screen = create_top_nav_screen_scaffold(cfg, /*scrollable=*/true);
    lv_obj_t *upper = screen.upper_body;
    lv_obj_set_flex_flow(upper, LV_FLEX_FLOW_COLUMN);
    lv_obj_set_flex_align(upper, LV_FLEX_ALIGN_START, LV_FLEX_ALIGN_CENTER, LV_FLEX_ALIGN_CENTER);
    lv_obj_set_style_pad_row(upper, COMPONENT_PADDING, LV_PART_MAIN);
    const int32_t width = lv_obj_get_content_width(screen.body);

    // the scale is visual only: the box of the code is given the height of the scaled line, the label centered in it
    int32_t scale = LV_SCALE_NONE * CODE_FONT_SIZE / KEYBOARD_FONT_BASE_SIZE;
    const int32_t line_h = lv_font_get_line_height(&KEYBOARD_FONT);
    lv_obj_t *box = lv_obj_create(upper);
    lv_obj_remove_style_all(box);
    lv_obj_set_size(box, width, line_h * scale / LV_SCALE_NONE);
    lv_obj_t *code = plain_label(box, &KEYBOARD_FONT, ACCENT_COLOR);
    lv_label_set_text(code, cfg_string(cfg, "code").c_str());
    lv_obj_center(code);
    lv_obj_set_style_transform_pivot_x(code, LV_PCT(50), LV_PART_MAIN);
    lv_obj_set_style_transform_pivot_y(code, LV_PCT(50), LV_PART_MAIN);
    lv_obj_set_style_transform_scale(code, scale, LV_PART_MAIN);

    lv_obj_t *text = plain_label(upper, &BODY_FONT, BODY_FONT_COLOR);
    lv_label_set_long_mode(text, LV_LABEL_LONG_WRAP);
    lv_obj_set_width(text, width);
    lv_obj_set_style_text_align(text, LV_TEXT_ALIGN_CENTER, LV_PART_MAIN);
    lv_label_set_text(text, cfg_string(cfg, "text").c_str());
    apply_body_tight_line_spacing(text);

    const std::string warning = cfg_string(cfg, "warning");
    if (!warning.empty()) {
        lv_obj_set_style_pad_row(upper, LIST_ITEM_PADDING, LV_PART_MAIN);
        lv_obj_t *label = plain_label(upper, &BODY_FONT, WARNING_COLOR);
        lv_label_set_long_mode(label, LV_LABEL_LONG_WRAP);
        lv_obj_set_width(label, width);
        lv_obj_set_style_text_align(label, LV_TEXT_ALIGN_CENTER, LV_PART_MAIN);
        lv_label_set_text(label, warning.c_str());
        apply_body_tight_line_spacing(label);
    }

    // the last button must end EDGE_PADDING above the bottom of the display, as on a screen that fits
    if (screen.button_list_count) {
        lv_obj_update_layout(screen.screen);
        lv_area_t last;
        lv_obj_get_coords(screen.button_list[screen.button_list_count - 1], &last);
        const int32_t over = last.y2 + 1 + EDGE_PADDING - lv_display_get_vertical_resolution(NULL);
        if (over > 0) {
            const int32_t box_h = lv_obj_get_height(box) - over;
            scale = box_h > line_h ? LV_SCALE_NONE * box_h / line_h : LV_SCALE_NONE;
            lv_obj_set_height(box, line_h * scale / LV_SCALE_NONE);
            lv_obj_set_style_transform_scale(code, scale, LV_PART_MAIN);
        }
    }

    bind_screen_navigation(cfg, screen, /*default_initial_index=*/0);
    load_screen_and_cleanup_previous(screen.screen);
}
