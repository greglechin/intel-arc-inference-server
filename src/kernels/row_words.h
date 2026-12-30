// row_words.h - what a list's or a chunk's rows are, a line of ROW_WORDS u32 a row, for kernels that take any rows of any
// requests: the host's copy is mqb::blocks::RowWords.
#ifndef B70_ROW_WORDS_H
#define B70_ROW_WORDS_H
#define ROW_WORDS 16
#define RW_REQUEST 0     // whose row
#define RW_POS 1         // the position its K, V and key are stored at
#define RW_PARENT 2      // the row it follows, NO_ROW: the request's state
#define RW_BACK 3        // [3]: the rows one, two and three before it: a row of the list, or KEPT_ROW | a row of the request's kept ones
#define RW_SEEN 6        // it reads the positions below this one
#define RW_MASK 7        // [2]: and those SEEN + i with bit i (a tree's: its ancestors and itself)
#define RW_PAGES 9       // the first entry of its request in the table of pages
#define NO_ROW 0xFFFFFFFFu
#define KEPT_ROW 0x80000000u
#define KV_PAGE 2048

inline bool row_sees(__global const uint* restrict w, uint p) {
  const uint seen = w[RW_SEEN];
  if (p < seen) return true;
  const uint i = p - seen;
  return i < 64 && ((w[RW_MASK + i / 32] >> (i % 32)) & 1u) != 0u;
}
// The place of position p in the pool.
inline size_t pool_row(__global const uint* restrict w, __global const uint* restrict pages, uint p) {
  return (size_t)pages[w[RW_PAGES] + p / KV_PAGE] * KV_PAGE + p % KV_PAGE;
}
#endif
