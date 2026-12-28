#pragma once
#include <stddef.h>
#include <stdint.h>

// One encoder per response. The seekable variant reserves a gapless Info frame.
typedef struct lame_global_struct SPMp3;
SPMp3 *sp_mp3_open(int stream);
void sp_mp3_close(SPMp3 *);
int sp_mp3_encode(SPMp3 *, const float *samples, int frames, uint8_t *output, int capacity);
int sp_mp3_patch(SPMp3 *, uint8_t *output, size_t capacity, size_t *offset);
