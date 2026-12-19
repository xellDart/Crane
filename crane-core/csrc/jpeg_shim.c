/* JPEG -> 8-bit RGB through the system libjpeg(-turbo), with library defaults (slow integer
 * IDCT, fancy upsampling): the same pixels Pillow produces. Returns 0 on success,
 * 1 on a decode error, 2 for colour spaces the caller should handle elsewhere. */
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <jpeglib.h>

struct crane_err {
    struct jpeg_error_mgr pub;
    jmp_buf jb;
};

static void on_error(j_common_ptr c) { longjmp(((struct crane_err *)c->err)->jb, 1); }
static void on_message(j_common_ptr c) { (void)c; }

int crane_jpeg_rgb(const unsigned char *buf, unsigned long n, unsigned char **out, int *w, int *h) {
    struct jpeg_decompress_struct c;
    struct crane_err e;
    unsigned char *volatile px = NULL;
    c.err = jpeg_std_error(&e.pub);
    e.pub.error_exit = on_error;
    e.pub.output_message = on_message;
    if (setjmp(e.jb)) {
        jpeg_destroy_decompress(&c);
        free(px);
        return 1;
    }
    jpeg_create_decompress(&c);
    jpeg_mem_src(&c, (unsigned char *)buf, n);
    jpeg_read_header(&c, TRUE);
    if (c.jpeg_color_space == JCS_CMYK || c.jpeg_color_space == JCS_YCCK) {
        jpeg_destroy_decompress(&c);
        return 2;
    }
    c.out_color_space = JCS_RGB;
    jpeg_start_decompress(&c);
    *w = (int)c.output_width;
    *h = (int)c.output_height;
    px = malloc((size_t)c.output_width * c.output_height * 3);
    if (!px) longjmp(e.jb, 1);
    while (c.output_scanline < c.output_height) {
        JSAMPROW row = px + (size_t)c.output_scanline * c.output_width * 3;
        jpeg_read_scanlines(&c, &row, 1);
    }
    jpeg_finish_decompress(&c);
    jpeg_destroy_decompress(&c);
    *out = px;
    return 0;
}

void crane_jpeg_free(unsigned char *p) { free(p); }
