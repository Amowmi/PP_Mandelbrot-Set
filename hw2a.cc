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
#include <pthread.h>
#include <immintrin.h>

char* filename;
int thread_num, iters, width, height, *image;
double left, right, lower, upper;

pthread_mutex_t mutex;
int cur_height = 0;

png_bytep* rows;

// Function to write the image
#include <pthread.h>
#include <stdlib.h>
#include <png.h>
#include <assert.h>


void* process_rows(void* arg) {
    int thread_id = *((int*)arg);

    for (int y = thread_id; y < height; y+=thread_num) {
        png_bytep row = rows[y];
        for (int x = 0; x < width; ++x) {
            int p = image[(height - 1 - y) * width + x];
            png_bytep color = row + x * 3;
            if (p != iters) {
                if (p & 16) {
                    color[0] = 240;
                    color[1] = color[2] = (p & 15) << 4;
                } else {
                    color[0] = (p & 15) << 4;
                }
            }
        }
    }
    return NULL;
}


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
    png_write_info(png_ptr, info_ptr);
    png_set_compression_level(png_ptr, 1);

    rows = (png_bytep*)malloc(height * sizeof(png_bytep));
    for (int y = 0; y < height; ++y) {
        rows[y] = (png_bytep)malloc(3 * width * sizeof(png_byte));
    }

    pthread_t threads[thread_num];

    for (int i = 0; i < thread_num; ++i) {
        pthread_create(&threads[i], NULL, process_rows, new int(i));
    }

    for (int i = 0; i < thread_num; ++i) {
        pthread_join(threads[i], NULL);
    }

    for (int y = 0; y < height; ++y) {
        png_write_row(png_ptr, rows[y]);
        free(rows[y]);
    }
    free(rows);

    png_write_end(png_ptr, NULL);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    fclose(fp);
}


// Mandelbrot computation for a single pixel
void mandelbrot_pixel(int start_p, int end_p) {
    // int start_p = *((int*)arg);
    int i = 0;
    const double y_base = (upper - lower) / height;
    const double x_base = (right - left) / width;
    const __m256i vec_iter =  _mm256_set1_epi32(iters);
    const __m256i vec_num_1 = _mm256_set1_epi32(1);
    const __m512d vec_num_2 = _mm512_set1_pd(2);
    const __m512d vec_num_4 = _mm512_set1_pd(4);
    const __m512d vec_x_base = _mm512_set1_pd(x_base);
    const __m512d vec_left = _mm512_set1_pd(left);

    __m512d vec_x0, vec_x, vec_x_s, vec_y, vec_y_s, vec_length_squared, vec_temp;
    __m512d vec_x0_, vec_x_, vec_x_s_, vec_y_, vec_y_s_, vec_length_squared_, vec_temp_;
    __m512d vec_x0__, vec_x__, vec_x_s__, vec_y__, vec_y_s__, vec_length_squared__, vec_temp__;
    __m512d vec_x0_4, vec_x_4, vec_x_s_4, vec_y_4, vec_y_s_4, vec_length_squared_4, vec_temp_4;
    __m256i vec_repeats, vec_repeats_, vec_repeats__, vec_repeats_4;
    __mmask8 cont, cont_, cont__, cont_4;
    
    for (int j = start_p; j < end_p; ++j) {
        
        double y0 = j * y_base + lower;
        __m512d vec_y0 = _mm512_set1_pd(y0);
        for (i = 0; i < width; ) {
            if(i + 31 < width){
                double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                                i + 4.0, i + 5.0, i + 6.0, i + 7.0};
                double x0_[8] = {i + 8.0, i + 9.0, i + 10.0, i + 11.0,
                                 i + 12.0, i + 13.0, i + 14.0, i + 15.0};
                double x0__[8] = {i + 16.0, i + 17.0, i + 18.0, i + 19.0,
                                 i + 20.0, i + 21.0, i + 22.0, i + 23.0};
                double x0_4[8] = {i + 24.0, i + 25.0, i + 26.0, i + 27.0,
                                 i + 28.0, i + 29.0, i + 30.0, i + 31.0};

                vec_x0 = _mm512_load_pd(x0);
                vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
                vec_x = _mm512_set1_pd(0);
                vec_x_s = _mm512_set1_pd(0);
                vec_y = _mm512_set1_pd(0);
                vec_y_s = _mm512_set1_pd(0);
                vec_length_squared = _mm512_set1_pd(0);
                vec_repeats = _mm256_set1_epi32(0);
                cont = 0xFF;

                vec_x0_ = _mm512_load_pd(x0_);
                vec_x0_ = _mm512_fmadd_pd(vec_x0_, vec_x_base, vec_left);
                vec_x_ = _mm512_set1_pd(0);
                vec_x_s_ = _mm512_set1_pd(0);
                vec_y_ = _mm512_set1_pd(0);
                vec_y_s_ = _mm512_set1_pd(0);
                vec_length_squared_ = _mm512_set1_pd(0);
                vec_repeats_ = _mm256_set1_epi32(0);
                cont_ = 0xFF;

                vec_x0__ = _mm512_load_pd(x0__);
                vec_x0__ = _mm512_fmadd_pd(vec_x0__, vec_x_base, vec_left);
                vec_x__ = _mm512_set1_pd(0);
                vec_x_s__ = _mm512_set1_pd(0);
                vec_y__ = _mm512_set1_pd(0);
                vec_y_s__ = _mm512_set1_pd(0);
                vec_length_squared__ = _mm512_set1_pd(0);
                vec_repeats__ = _mm256_set1_epi32(0);
                cont__ = 0xFF;

                vec_x0_4 = _mm512_load_pd(x0_4);
                vec_x0_4 = _mm512_fmadd_pd(vec_x0_4, vec_x_base, vec_left);
                vec_x_4 = _mm512_set1_pd(0);
                vec_x_s_4 = _mm512_set1_pd(0);
                vec_y_4 = _mm512_set1_pd(0);
                vec_y_s_4 = _mm512_set1_pd(0);
                vec_length_squared_4 = _mm512_set1_pd(0);
                vec_repeats_4 = _mm256_set1_epi32(0);
                cont_4 = 0xFF;

                do{
                    vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                    vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                    vec_x = vec_temp;
                    vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                    vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                    vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                    vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                    cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                    cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);

                    vec_temp_ = _mm512_add_pd(_mm512_sub_pd(vec_x_s_, vec_y_s_), vec_x0_);
                    vec_y_ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x_, vec_y_), vec_y0);
                    vec_x_ = vec_temp_;
                    vec_x_s_ = _mm512_mul_pd(vec_x_, vec_x_);
                    vec_y_s_ = _mm512_mul_pd(vec_y_, vec_y_);
                    vec_length_squared_ = _mm512_add_pd(vec_x_s_, vec_y_s_);
                    vec_repeats_ = _mm256_mask_add_epi32(vec_repeats_, cont_, vec_repeats_, vec_num_1);
                    cont_ = _mm512_cmp_pd_mask(vec_length_squared_, vec_num_4, _CMP_LT_OS);
                    cont_ = _mm256_mask_cmp_epi32_mask(cont_, vec_repeats_, vec_iter, _CMP_LT_OS);
                    
                    vec_temp__ = _mm512_add_pd(_mm512_sub_pd(vec_x_s__, vec_y_s__), vec_x0__);
                    vec_y__ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x__, vec_y__), vec_y0);
                    vec_x__ = vec_temp__;
                    vec_x_s__ = _mm512_mul_pd(vec_x__, vec_x__);
                    vec_y_s__ = _mm512_mul_pd(vec_y__, vec_y__);
                    vec_length_squared__ = _mm512_add_pd(vec_x_s__, vec_y_s__);
                    vec_repeats__ = _mm256_mask_add_epi32(vec_repeats__, cont__, vec_repeats__, vec_num_1);
                    cont__ = _mm512_cmp_pd_mask(vec_length_squared__, vec_num_4, _CMP_LT_OS);
                    cont__ = _mm256_mask_cmp_epi32_mask(cont__, vec_repeats__, vec_iter, _CMP_LT_OS);

                    vec_temp_4 = _mm512_add_pd(_mm512_sub_pd(vec_x_s_4, vec_y_s_4), vec_x0_4);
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

                vec_x0 = _mm512_load_pd(x0);
                vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
                vec_x = _mm512_set1_pd(0);
                vec_x_s = _mm512_set1_pd(0);
                vec_y = _mm512_set1_pd(0);
                vec_y_s = _mm512_set1_pd(0);
                vec_length_squared = _mm512_set1_pd(0);
                vec_repeats = _mm256_set1_epi32(0);
                cont = 0xFF;

                vec_x0_ = _mm512_load_pd(x0_);
                vec_x0_ = _mm512_fmadd_pd(vec_x0_, vec_x_base, vec_left);
                vec_x_ = _mm512_set1_pd(0);
                vec_x_s_ = _mm512_set1_pd(0);
                vec_y_ = _mm512_set1_pd(0);
                vec_y_s_ = _mm512_set1_pd(0);
                vec_length_squared_ = _mm512_set1_pd(0);
                vec_repeats_ = _mm256_set1_epi32(0);
                cont_ = 0xFF;

                vec_x0__ = _mm512_load_pd(x0__);
                vec_x0__ = _mm512_fmadd_pd(vec_x0__, vec_x_base, vec_left);
                vec_x__ = _mm512_set1_pd(0);
                vec_x_s__ = _mm512_set1_pd(0);
                vec_y__ = _mm512_set1_pd(0);
                vec_y_s__ = _mm512_set1_pd(0);
                vec_length_squared__ = _mm512_set1_pd(0);
                vec_repeats__ = _mm256_set1_epi32(0);
                cont__ = 0xFF;

                do{
                    vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                    vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                    vec_x = vec_temp;
                    vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                    vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                    vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                    vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                    cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                    cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);

                    vec_temp_ = _mm512_add_pd(_mm512_sub_pd(vec_x_s_, vec_y_s_), vec_x0_);
                    vec_y_ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x_, vec_y_), vec_y0);
                    vec_x_ = vec_temp_;
                    vec_x_s_ = _mm512_mul_pd(vec_x_, vec_x_);
                    vec_y_s_ = _mm512_mul_pd(vec_y_, vec_y_);
                    vec_length_squared_ = _mm512_add_pd(vec_x_s_, vec_y_s_);
                    vec_repeats_ = _mm256_mask_add_epi32(vec_repeats_, cont_, vec_repeats_, vec_num_1);
                    cont_ = _mm512_cmp_pd_mask(vec_length_squared_, vec_num_4, _CMP_LT_OS);
                    cont_ = _mm256_mask_cmp_epi32_mask(cont_, vec_repeats_, vec_iter, _CMP_LT_OS);
                    
                    vec_temp__ = _mm512_add_pd(_mm512_sub_pd(vec_x_s__, vec_y_s__), vec_x0__);
                    vec_y__ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x__, vec_y__), vec_y0);
                    vec_x__ = vec_temp__;
                    vec_x_s__ = _mm512_mul_pd(vec_x__, vec_x__);
                    vec_y_s__ = _mm512_mul_pd(vec_y__, vec_y__);
                    vec_length_squared__ = _mm512_add_pd(vec_x_s__, vec_y_s__);
                    vec_repeats__ = _mm256_mask_add_epi32(vec_repeats__, cont__, vec_repeats__, vec_num_1);
                    cont__ = _mm512_cmp_pd_mask(vec_length_squared__, vec_num_4, _CMP_LT_OS);
                    cont__ = _mm256_mask_cmp_epi32_mask(cont__, vec_repeats__, vec_iter, _CMP_LT_OS);
                } while(cont || cont_ || cont__);
                _mm256_storeu_si256((__m256i*)&image[j * width + i], vec_repeats);
                _mm256_storeu_si256((__m256i*)&image[j * width + i + 8], vec_repeats_);
                _mm256_storeu_si256((__m256i*)&image[j * width + i + 16], vec_repeats__);
                i += 24;
            }
            else if(i + 15 < width){
                double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                                i + 4.0, i + 5.0, i + 6.0, i + 7.0};
                double x0_[8] = {i + 8.0, i + 9.0, i + 10.0, i + 11.0,
                                 i + 12.0, i + 13.0, i + 14.0, i + 15.0};

                vec_x0 = _mm512_load_pd(x0);
                vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
                vec_x = _mm512_set1_pd(0);
                vec_x_s = _mm512_set1_pd(0);
                vec_y = _mm512_set1_pd(0);
                vec_y_s = _mm512_set1_pd(0);
                vec_length_squared = _mm512_set1_pd(0);
                vec_repeats = _mm256_set1_epi32(0);
                cont = 0xFF;

                vec_x0_ = _mm512_load_pd(x0_);
                vec_x0_ = _mm512_fmadd_pd(vec_x0_, vec_x_base, vec_left);
                vec_x_ = _mm512_set1_pd(0);
                vec_x_s_ = _mm512_set1_pd(0);
                vec_y_ = _mm512_set1_pd(0);
                vec_y_s_ = _mm512_set1_pd(0);
                vec_length_squared_ = _mm512_set1_pd(0);
                vec_repeats_ = _mm256_set1_epi32(0);
                cont_ = 0xFF;

                do{
                    vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                    vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                    vec_x = vec_temp;
                    vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                    vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                    vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                    vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                    cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                    cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);

                    vec_temp_ = _mm512_add_pd(_mm512_sub_pd(vec_x_s_, vec_y_s_), vec_x0_);
                    vec_y_ = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x_, vec_y_), vec_y0);
                    vec_x_ = vec_temp_;
                    vec_x_s_ = _mm512_mul_pd(vec_x_, vec_x_);
                    vec_y_s_ = _mm512_mul_pd(vec_y_, vec_y_);
                    vec_length_squared_ = _mm512_add_pd(vec_x_s_, vec_y_s_);
                    vec_repeats_ = _mm256_mask_add_epi32(vec_repeats_, cont_, vec_repeats_, vec_num_1);
                    cont_ = _mm512_cmp_pd_mask(vec_length_squared_, vec_num_4, _CMP_LT_OS);
                    cont_ = _mm256_mask_cmp_epi32_mask(cont_, vec_repeats_, vec_iter, _CMP_LT_OS);
                } while(cont || cont_);
                _mm256_storeu_si256((__m256i*)&image[j * width + i], vec_repeats);
                _mm256_storeu_si256((__m256i*)&image[j * width + i + 8], vec_repeats_);
                i += 16;
            }
            else if(i + 7 < width){
                double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                                i + 4.0, i + 5.0, i + 6.0, i + 7.0};
                vec_x0 = _mm512_load_pd(x0);
                vec_x0 = _mm512_fmadd_pd(vec_x0, vec_x_base, vec_left);
                vec_x = _mm512_set1_pd(0);
                vec_x_s = _mm512_set1_pd(0);
                vec_y = _mm512_set1_pd(0);
                vec_y_s = _mm512_set1_pd(0);
                vec_length_squared = _mm512_set1_pd(0);
                vec_repeats = _mm256_set1_epi32(0);
                cont = 0xFF;
                do{
                    vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                    vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                    vec_x = vec_temp;
                    vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                    vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                    vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                    vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                    cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                    cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);
                } while(cont);
                _mm256_storeu_si256((__m256i*)&image[j * width + i], vec_repeats);
                i += 8;
            }
            else if(i + 3 < width){
                double x0[8] = {i + 0.0, i + 1.0, i + 2.0, i + 3.0,
                                0.0, 0.0, 0.0, 0.0};
                vec_x0 = _mm512_fmadd_pd(_mm512_load_pd(x0), vec_x_base, vec_left);
                vec_x = _mm512_set1_pd(0);
                vec_x_s = _mm512_set1_pd(0);
                vec_y = _mm512_set1_pd(0);
                vec_y_s = _mm512_set1_pd(0);
                vec_length_squared = _mm512_set1_pd(0);
                vec_repeats = _mm256_set1_epi32(0);
                cont = 0xFF;
                do{
                    vec_temp = _mm512_add_pd(_mm512_sub_pd(vec_x_s, vec_y_s), vec_x0);
                    vec_y = _mm512_fmadd_pd(vec_num_2, _mm512_mul_pd(vec_x, vec_y), vec_y0);
                    vec_x = vec_temp;
                    vec_x_s = _mm512_mul_pd(vec_x, vec_x);
                    vec_y_s = _mm512_mul_pd(vec_y, vec_y);
                    vec_length_squared = _mm512_add_pd(vec_x_s, vec_y_s);
                    vec_repeats = _mm256_mask_add_epi32(vec_repeats, cont, vec_repeats, vec_num_1);
                    cont = _mm512_cmp_pd_mask(vec_length_squared, vec_num_4, _CMP_LT_OS);
                    cont = _mm256_mask_cmp_epi32_mask(cont, vec_repeats, vec_iter, _CMP_LT_OS);
                } while(cont);
                
                __m128i vec_repeats_trans = _mm256_extracti128_si256(vec_repeats, 0); 
                _mm_storeu_si128((__m128i*)&image[j * width + i], vec_repeats_trans);
                i += 4;
            }
            else{
                double x0 = i * x_base + left;
                int repeats = 0;
                double x = 0, x_s = 0;
                double y = 0, y_s = 0;
                double length_squared = 0;
                do{
                    double temp = x_s - y_s + x0;
                    y = 2 * x * y + y0;
                    x = temp;
                    x_s = x * x;
                    y_s = y * y;
                    length_squared = x_s + y_s;
                    ++repeats;
                } while(repeats < iters && length_squared < 4);
                image[j * width + i] = repeats;
                ++i;
            }
        }
    }
    // pthread_exit(NULL);
}

void* calculate(void* threadid) {
    int cur_row;
    int inc = 1;
    while(1) {
        pthread_mutex_lock(&mutex);
        cur_row = cur_height;
        cur_height += inc;
        pthread_mutex_unlock(&mutex);
        if(cur_row >= height) {
            break;
        }
        int end_row;
        if(cur_row + inc <= height) end_row = cur_row + inc;
        else end_row = height;
        mandelbrot_pixel(cur_row, end_row);      
    }
    pthread_exit(NULL);
}

int main(int argc, char** argv) {
    /* detect how many CPUs are available */
    cpu_set_t cpu_set;
    sched_getaffinity(0, sizeof(cpu_set), &cpu_set);
    thread_num = CPU_COUNT(&cpu_set);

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


    /* allocate memory for image */
    image = (int*)malloc(width * height * sizeof(int));
    assert(image);
    // Create thread pool
    pthread_t threads[thread_num];
    // Create threads
    for (int i = 0; i < thread_num; i++) {
        // thread_data[i].thread_id = i;  // Set the thread ID
        // if (pthread_create(&threads[i], NULL, calculate, new int(i)) != 0) {
        //     fprintf(stderr, "Error creating thread %d\n", i);
        //     return 1;
        // }
        pthread_create(&threads[i], NULL, calculate, nullptr);
    }
    // Join threads
    for (int i = 0; i < thread_num; ++i) {
        pthread_join(threads[i], NULL);
    }
    // Write the image to a PNG file
    write_png(filename, iters, width, height, image);
    // Cleanup
    free(image);

    return 0;
}
