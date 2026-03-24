#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define PNG_NO_SETJMP
#include <sched.h>
#include <assert.h>
#include <png.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <mpi.h>
#include <immintrin.h>

char* filename;
int thread_num, iters, width, height, *image;
// int num_row, left_row;
double left, right, lower, upper;

// Function to write the image
void write_png(const char* filename, int iters, int width, int height, const int* buffer) {
    FILE* fp = fopen(filename, "wb");
    assert(fp);
    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    assert(png_ptr);
    png_infop info_ptr = png_create_info_struct(png_ptr);
    assert(info_ptr);
    png_init_io(png_ptr, fp);
    png_set_IHDR(png_ptr, info_ptr, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_set_filter(png_ptr, 0, PNG_NO_FILTERS);
    png_write_info(png_ptr, info_ptr);
    png_set_compression_level(png_ptr, 1);
    size_t row_size = 3 * width * sizeof(png_byte);
    png_bytep row = (png_bytep)malloc(row_size);
    for (int y = 0; y < height; ++y) {
        memset(row, 0, row_size);
        for (int x = 0; x < width; ++x) {
            int p = buffer[(height - 1 - y) * width + x];
            png_bytep color = row + x * 3;
            if (p != iters) {
                if (p & 16) {
                    color[0] = 240;
                    color[1] = color[2] = p % 16 * 16;
                } else {
                    color[0] = p % 16 * 16;
                }
            }
        }
        png_write_row(png_ptr, row);
    }
    free(row);
    png_write_end(png_ptr, NULL);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    fclose(fp);
}

// Mandelbrot computation for each pixel, using OpenMP for parallelism within each process
void compute_mandelbrot(int j) {
    int i = 0; // private
    const double y_base = (upper - lower) / height;
    const double x_base = (right - left) / width;
    const __m256i vec_iter =  _mm256_set1_epi32(iters); 
    const __m256i vec_num_1 = _mm256_set1_epi32(1);
    const __m512d vec_num_2 = _mm512_set1_pd(2);
    const __m512d vec_num_4 = _mm512_set1_pd(4);
    const __m512d vec_x_base = _mm512_set1_pd(x_base);
    const __m512d vec_left = _mm512_set1_pd(left);

    double y0 = j * y_base + lower;
    __m512d vec_y0 = _mm512_set1_pd(y0);

    for (int i = 0; i < width;) {
        if(i + 31 < width){
                double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                                i + 4.0, i + 5.0, i + 6.0, i + 7.0};
                double x0_[8] = {i + 8.0, i + 9.0, i + 10.0, i + 11.0,
                                 i + 12.0, i + 13.0, i + 14.0, i + 15.0};
                double x0__[8] = {i + 16.0, i + 17.0, i + 18.0, i + 19.0,
                                 i + 20.0, i + 21.0, i + 22.0, i + 23.0};
                double x0_4[8] = {i + 24.0, i + 25.0, i + 26.0, i + 27.0,
                                 i + 28.0, i + 29.0, i + 30.0, i + 31.0};

                __m512d vec_x0 = _mm512_load_pd(x0);
                vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
                __m512d vec_x = _mm512_set1_pd(0);
                __m512d vec_x_s = _mm512_set1_pd(0);
                __m512d vec_y = _mm512_set1_pd(0);
                __m512d vec_y_s = _mm512_set1_pd(0);
                __m512d vec_length_squared = _mm512_set1_pd(0);
                __m256i vec_repeats = _mm256_set1_epi32(0);
                __mmask8 cont = 0xFF;

                __m512d vec_x0_ = _mm512_load_pd(x0_);
                vec_x0_ = _mm512_fmadd_pd(vec_x0_, vec_x_base, vec_left);
                __m512d vec_x_ = _mm512_set1_pd(0);
                __m512d vec_x_s_ = _mm512_set1_pd(0);
                __m512d vec_y_ = _mm512_set1_pd(0);
                __m512d vec_y_s_ = _mm512_set1_pd(0);
                __m512d vec_length_squared_ = _mm512_set1_pd(0);
                __m256i vec_repeats_ = _mm256_set1_epi32(0);
                __mmask8 cont_ = 0xFF;

                __m512d vec_x0__ = _mm512_load_pd(x0__);
                vec_x0__ = _mm512_fmadd_pd(vec_x0__, vec_x_base, vec_left);
                __m512d vec_x__ = _mm512_set1_pd(0);
                __m512d vec_x_s__ = _mm512_set1_pd(0);
                __m512d vec_y__ = _mm512_set1_pd(0);
                __m512d vec_y_s__ = _mm512_set1_pd(0);
                __m512d vec_length_squared__ = _mm512_set1_pd(0);
                __m256i vec_repeats__ = _mm256_set1_epi32(0);
                __mmask8 cont__ = 0xFF;

                __m512d vec_x0_4 = _mm512_load_pd(x0_4);
                vec_x0_4 = _mm512_fmadd_pd(vec_x0_4, vec_x_base, vec_left);
                __m512d vec_x_4 = _mm512_set1_pd(0);
                __m512d vec_x_s_4 = _mm512_set1_pd(0);
                __m512d vec_y_4 = _mm512_set1_pd(0);
                __m512d vec_y_s_4 = _mm512_set1_pd(0);
                __m512d vec_length_squared_4 = _mm512_set1_pd(0);
                __m256i vec_repeats_4 = _mm256_set1_epi32(0);
                __mmask8 cont_4 = 0xFF;

                do{
                    __m512d vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                    vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                    vec_x = vec_temp;
                    vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                    vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                    vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                    vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                    cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                    cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);

                    __m512d vec_temp_ = _mm512_add_pd(_mm512_sub_pd(vec_x_s_, vec_y_s_), vec_x0_);
                    vec_y_ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x_, vec_y_), vec_y0);
                    vec_x_ = vec_temp_;
                    vec_x_s_ = _mm512_mul_pd(vec_x_, vec_x_);
                    vec_y_s_ = _mm512_mul_pd(vec_y_, vec_y_);
                    vec_length_squared_ = _mm512_add_pd(vec_x_s_, vec_y_s_);
                    vec_repeats_ = _mm256_mask_add_epi32(vec_repeats_, cont_, vec_repeats_, vec_num_1);
                    cont_ = _mm512_cmp_pd_mask(vec_length_squared_, vec_num_4, _CMP_LT_OS);
                    cont_ = _mm256_mask_cmp_epi32_mask(cont_, vec_repeats_, vec_iter, _CMP_LT_OS);
                    
                    __m512d vec_temp__ = _mm512_add_pd(_mm512_sub_pd(vec_x_s__, vec_y_s__), vec_x0__);
                    vec_y__ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x__, vec_y__), vec_y0);
                    vec_x__ = vec_temp__;
                    vec_x_s__ = _mm512_mul_pd(vec_x__, vec_x__);
                    vec_y_s__ = _mm512_mul_pd(vec_y__, vec_y__);
                    vec_length_squared__ = _mm512_add_pd(vec_x_s__, vec_y_s__);
                    vec_repeats__ = _mm256_mask_add_epi32(vec_repeats__, cont__, vec_repeats__, vec_num_1);
                    cont__ = _mm512_cmp_pd_mask(vec_length_squared__, vec_num_4, _CMP_LT_OS);
                    cont__ = _mm256_mask_cmp_epi32_mask(cont__, vec_repeats__, vec_iter, _CMP_LT_OS);

                    __m512d vec_temp_4 = _mm512_add_pd(_mm512_sub_pd(vec_x_s_4, vec_y_s_4), vec_x0_4);
                    vec_y_4 = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x_4, vec_y_4), vec_y0);
                    vec_x_4 = vec_temp_4;
                    vec_x_s_4 = _mm512_mul_pd(vec_x_4, vec_x_4);
                    vec_y_s_4 = _mm512_mul_pd(vec_y_4, vec_y_4);
                    vec_length_squared_4 = _mm512_add_pd(vec_x_s_4, vec_y_s_4);
                    vec_repeats_4 = _mm256_mask_add_epi32(vec_repeats_4, cont_4, vec_repeats_4, vec_num_1);
                    cont_4 = _mm512_cmp_pd_mask(vec_length_squared_4, vec_num_4, _CMP_LT_OS);
                    cont_4 = _mm256_mask_cmp_epi32_mask(cont_4, vec_repeats_4, vec_iter, _CMP_LT_OS);
                } while(cont || cont_ || cont__ || cont_4);
                _mm256_storeu_si256((__m256i*)&image[j * width + i], vec_repeats);
                _mm256_storeu_si256((__m256i*)&image[j * width + i + 8], vec_repeats_);
                _mm256_storeu_si256((__m256i*)&image[j * width + i + 16], vec_repeats__);
                _mm256_storeu_si256((__m256i*)&image[j * width + i + 24], vec_repeats_4);

                i += 32;
            }
            else if(i + 23 < width){
            double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                            i + 4.0, i + 5.0, i + 6.0, i + 7.0};
            double x0_[8] = {i + 8.0, i + 9.0, i + 10.0, i + 11.0,
                                i + 12.0, i + 13.0, i + 14.0, i + 15.0};
            double x0__[8] = {i + 16.0, i + 17.0, i + 18.0, i + 19.0,
                                i + 20.0, i + 21.0, i + 22.0, i + 23.0};

            __m512d vec_x0 = _mm512_load_pd(x0);
            vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
            __m512d vec_x = _mm512_set1_pd(0);
            __m512d vec_x_s = _mm512_set1_pd(0);
            __m512d vec_y = _mm512_set1_pd(0);
            __m512d vec_y_s = _mm512_set1_pd(0);
            __m512d vec_length_squared = _mm512_set1_pd(0);
            __m256i vec_repeats = _mm256_set1_epi32(0);
            __mmask8 cont = 0xFF;

            __m512d vec_x0_ = _mm512_load_pd(x0_);
            vec_x0_ = _mm512_fmadd_pd(vec_x0_, vec_x_base, vec_left);
            __m512d vec_x_ = _mm512_set1_pd(0);
            __m512d vec_x_s_ = _mm512_set1_pd(0);
            __m512d vec_y_ = _mm512_set1_pd(0);
            __m512d vec_y_s_ = _mm512_set1_pd(0);
            __m512d vec_length_squared_ = _mm512_set1_pd(0);
            __m256i vec_repeats_ = _mm256_set1_epi32(0);
            __mmask8 cont_ = 0xFF;

            __m512d vec_x0__ = _mm512_load_pd(x0__);
            vec_x0__ = _mm512_fmadd_pd(vec_x0__, vec_x_base, vec_left);
            __m512d vec_x__ = _mm512_set1_pd(0);
            __m512d vec_x_s__ = _mm512_set1_pd(0);
            __m512d vec_y__ = _mm512_set1_pd(0);
            __m512d vec_y_s__ = _mm512_set1_pd(0);
            __m512d vec_length_squared__ = _mm512_set1_pd(0);
            __m256i vec_repeats__ = _mm256_set1_epi32(0);
            __mmask8 cont__ = 0xFF;

            do{
                __m512d vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                vec_x = vec_temp;
                vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);

                __m512d vec_temp_ = _mm512_add_pd(_mm512_sub_pd(vec_x_s_, vec_y_s_), vec_x0_);
                vec_y_ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x_, vec_y_), vec_y0);
                vec_x_ = vec_temp_;
                vec_x_s_ = _mm512_mul_pd(vec_x_, vec_x_);
                vec_y_s_ = _mm512_mul_pd(vec_y_, vec_y_);
                vec_length_squared_ = _mm512_add_pd(vec_x_s_, vec_y_s_);
                vec_repeats_ = _mm256_mask_add_epi32(vec_repeats_, cont_, vec_repeats_, vec_num_1);
                cont_ = _mm512_cmp_pd_mask(vec_length_squared_, vec_num_4, _CMP_LT_OS);
                cont_ = _mm256_mask_cmp_epi32_mask(cont_, vec_repeats_, vec_iter, _CMP_LT_OS);
                
                __m512d vec_temp__ = _mm512_add_pd(_mm512_sub_pd(vec_x_s__, vec_y_s__), vec_x0__);
                vec_y__ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x__, vec_y__), vec_y0);
                vec_x__ = vec_temp__;
                vec_x_s__ = _mm512_mul_pd(vec_x__, vec_x__);
                vec_y_s__ = _mm512_mul_pd(vec_y__, vec_y__);
                vec_length_squared__ = _mm512_add_pd(vec_x_s__, vec_y_s__);
                vec_repeats__ = _mm256_mask_add_epi32(vec_repeats__, cont__, vec_repeats__, vec_num_1);
                cont__ = _mm512_cmp_pd_mask(vec_length_squared__, vec_num_4, _CMP_LT_OS);
                cont__ = _mm256_mask_cmp_epi32_mask(cont__, vec_repeats__, vec_iter, _CMP_LT_OS);
            } while(cont || cont_ || cont__);
            _mm256_storeu_si256((__m256i*)&image[(j) * width + i], vec_repeats);
            _mm256_storeu_si256((__m256i*)&image[(j) * width + i + 8], vec_repeats_);
            _mm256_storeu_si256((__m256i*)&image[(j) * width + i + 16], vec_repeats__);

            i += 24;
        }
        else if(i + 15 < width){
            double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                            i + 4.0, i + 5.0, i + 6.0, i + 7.0};
            double x0_[8] = {i + 8.0, i + 9.0, i + 10.0, i + 11.0,
                                i + 12.0, i + 13.0, i + 14.0, i + 15.0};

            __m512d vec_x0 = _mm512_load_pd(x0);
            vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
            __m512d vec_x = _mm512_set1_pd(0);
            __m512d vec_x_s = _mm512_set1_pd(0);
            __m512d vec_y = _mm512_set1_pd(0);
            __m512d vec_y_s = _mm512_set1_pd(0);
            __m512d vec_length_squared = _mm512_set1_pd(0);
            __m256i vec_repeats = _mm256_set1_epi32(0);
            __mmask8 cont = 0xFF;

            __m512d vec_x0_ = _mm512_load_pd(x0_);
            vec_x0_ = _mm512_fmadd_pd(vec_x0_, vec_x_base, vec_left);
            __m512d vec_x_ = _mm512_set1_pd(0);
            __m512d vec_x_s_ = _mm512_set1_pd(0);
            __m512d vec_y_ = _mm512_set1_pd(0);
            __m512d vec_y_s_ = _mm512_set1_pd(0);
            __m512d vec_length_squared_ = _mm512_set1_pd(0);
            __m256i vec_repeats_ = _mm256_set1_epi32(0);
            __mmask8 cont_ = 0xFF;

            do{
                __m512d vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                vec_x = vec_temp;
                vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);

                __m512d vec_temp_ = _mm512_add_pd(_mm512_sub_pd(vec_x_s_, vec_y_s_), vec_x0_);
                vec_y_ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x_, vec_y_), vec_y0);
                vec_x_ = vec_temp_;
                vec_x_s_ = _mm512_mul_pd(vec_x_, vec_x_);
                vec_y_s_ = _mm512_mul_pd(vec_y_, vec_y_);
                vec_length_squared_ = _mm512_add_pd(vec_x_s_, vec_y_s_);
                vec_repeats_ = _mm256_mask_add_epi32(vec_repeats_, cont_, vec_repeats_, vec_num_1);
                cont_ = _mm512_cmp_pd_mask(vec_length_squared_, vec_num_4, _CMP_LT_OS);
                cont_ = _mm256_mask_cmp_epi32_mask(cont_, vec_repeats_, vec_iter, _CMP_LT_OS);
            } while(cont || cont_);
            _mm256_storeu_si256((__m256i*)&image[(j) * width + i], vec_repeats);
            _mm256_storeu_si256((__m256i*)&image[(j) * width + i + 8], vec_repeats_);

            i += 16;
        }
        else if (i + 7 < width) {
            double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                            i + 4.0, i + 5.0, i + 6.0, i + 7.0};
            __m512d vec_x0 = _mm512_load_pd(x0);
            vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
            __m512d vec_x = _mm512_set1_pd(0);
            __m512d vec_x_s = _mm512_set1_pd(0);
            __m512d vec_y = _mm512_set1_pd(0);
            __m512d vec_y_s = _mm512_set1_pd(0);
            __m512d vec_length_squared = _mm512_set1_pd(0);
            __m256i vec_repeats = _mm256_set1_epi32(0);
            __mmask8 cont = 0xFF;

            do {
                __m512d vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                vec_x = vec_temp;
                vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);
            } while (cont);

            _mm256_storeu_si256((__m256i*)&image[(j) * width + i], vec_repeats);
            i += 8;
        }
        else if(i + 3 < width){
            double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                            i + 0.0, i + 1.0, i + 2.0, i + 3.0};
            __m512d vec_x0 = _mm512_load_pd(x0);
            vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
            __m512d vec_x = _mm512_set1_pd(0);
            __m512d vec_x_s = _mm512_set1_pd(0);
            __m512d vec_y = _mm512_set1_pd(0);
            __m512d vec_y_s = _mm512_set1_pd(0);
            __m512d vec_length_squared = _mm512_set1_pd(0);
            __m256i vec_repeats = _mm256_set1_epi32(0);
            __mmask8 cont = 0xFF;

            do {
                __m512d vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                vec_x = vec_temp;
                vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);
            } while (cont);
            __m128i vec_repeats_trans = _mm256_extracti128_si256(vec_repeats, 0); 
            _mm_storeu_si128((__m128i*)&image[(j) * width + i], vec_repeats_trans);

            i += 4;
        } 
        else {
            double x0 = i * x_base + left;
            int repeats = 0;
            double x = 0, x_s = 0;
            double y = 0, y_s = 0;
            double length_squared = 0;

            do {
                double temp = x_s - y_s + x0;
                y = 2 * x * y + y0;
                x = temp;
                x_s = x * x;
                y_s = y * y;
                length_squared = x_s + y_s;
                ++repeats;
            } while (repeats < iters && length_squared < 4);

            image[(j) * width + i] = repeats;
            ++i;
        }
    }

}

int main(int argc, char** argv) {
    cpu_set_t cpu_set;
    sched_getaffinity(0, sizeof(cpu_set), &cpu_set);
    thread_num = CPU_COUNT(&cpu_set);

    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* argument parsing */
    assert(argc == 9);
    filename = argv[1];
    iters = strtol(argv[2], 0, 10);
    left = strtod(argv[3], 0);
    right = strtod(argv[4], 0);
    lower = strtod(argv[5], 0);
    upper = strtod(argv[6], 0);
    width = strtol(argv[7], 0, 10);
    height = strtol(argv[8], 0, 10);

    image = (int*) calloc(width * height, sizeof(int));
    assert(image);

    #pragma omp parallel for schedule(dynamic)
    for(int r = rank; r < height; r += size){
        compute_mandelbrot(r);
    }
    int *reduced_image = NULL;
    if (rank == 0) {
        reduced_image = (int*)malloc(height * width * sizeof(int));
    }
    MPI_Reduce(image, reduced_image, height*width, MPI_INT, MPI_BOR, 0, MPI_COMM_WORLD);

    // MPI_Reduce(image, image, height*width, MPI_INT, MPI_BOR, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        write_png(filename, iters, width, height, reduced_image);
    } 

    // Cleanup
    free(image);

    MPI_Finalize();
    return 0;
}
