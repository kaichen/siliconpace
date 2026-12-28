#include "MP3.h"
#include <lame/lame.h>

SPMp3 *sp_mp3_open(int stream) {
    lame_t enc = lame_init();
    if (!enc) return NULL;
    lame_set_in_samplerate(enc, 44100);
    lame_set_num_channels(enc, 1);
    lame_set_mode(enc, MONO);
    lame_set_brate(enc, 128);
    lame_set_bWriteVbrTag(enc, !stream);
    if (stream) {
        lame_set_write_id3tag_automatic(enc, 0);
    } else {
        id3tag_init(enc);
        id3tag_set_title(enc, "PaceSpeech");
        id3tag_v2_only(enc);
    }
    if (lame_init_params(enc) < 0) {
        lame_close(enc);
        return NULL;
    }
    return enc;
}

void sp_mp3_close(SPMp3 *enc) { lame_close(enc); }

int sp_mp3_encode(SPMp3 *enc, const float *samples, int frames, uint8_t *output, int capacity) {
    return samples ? lame_encode_buffer_ieee_float(enc, samples, NULL, frames, output, capacity)
                   : lame_encode_flush(enc, output, capacity);
}

int sp_mp3_patch(SPMp3 *enc, uint8_t *output, size_t capacity, size_t *offset) {
    *offset = lame_get_id3v2_tag(enc, NULL, 0);
    size_t n = lame_get_lametag_frame(enc, output, capacity);
    return n > 0 && n <= capacity ? (int)n : -1;
}
