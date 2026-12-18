/* egl_device_shim — LD_PRELOAD library that makes Blender's EEVEE (--background) render on one chosen GPU.
 *
 * Blender resolves EGL through a statically linked libepoxy, which dlopen()s libEGL.so.1 and looks functions
 * up with dlsym(); NVIDIA's EGL then renders on GPU 0 for the default / surfaceless display and ignores
 * CUDA_VISIBLE_DEVICES. This shim interposes dlsym: with EGL_DEVICE_INDEX=<n> set, eglGetDisplay and
 * eglGetPlatformDisplay return the EGL display of device n (EGL_EXT_platform_device), and
 * eglQueryDevicesEXT reports only that device. EGL_SHIM_LOG=1 prints the EGL symbols looked up.
 *
 *   gcc -shared -fPIC -O2 -o egl_device_shim.so egl_device_shim.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int EGLBoolean;
typedef int EGLint;
typedef unsigned int EGLenum;
typedef void *EGLDisplay;
typedef void *EGLDeviceEXT;
typedef void *EGLNativeDisplayType;
#define EGL_PLATFORM_DEVICE_EXT 0x313F

static void *(*real_dlsym)(void *, const char *) = 0;
static EGLDisplay (*r_getplat)(EGLenum, void *, const EGLint *) = 0;
static EGLBoolean (*r_query)(EGLint, EGLDeviceEXT *, EGLint *) = 0;
static EGLDisplay (*r_getdisp)(EGLNativeDisplayType) = 0;

static void init_real(void) {
    if (!real_dlsym) {
        real_dlsym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
        if (!real_dlsym) real_dlsym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    }
}

static int wanted(void) {
    const char *s = getenv("EGL_DEVICE_INDEX");
    return s ? atoi(s) : -1;
}

static void load_egl(void) {
    if (r_getplat && r_query) return;
    void *h = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return;
    r_getplat = real_dlsym(h, "eglGetPlatformDisplay");
    r_query = real_dlsym(h, "eglQueryDevicesEXT");
    r_getdisp = real_dlsym(h, "eglGetDisplay");
    /* extension entry points are only reachable through eglGetProcAddress in libglvnd */
    void *(*getproc)(const char *) = real_dlsym(h, "eglGetProcAddress");
    if (!r_query && getproc) r_query = getproc("eglQueryDevicesEXT");
    if (!r_getplat && getproc) r_getplat = getproc("eglGetPlatformDisplay");
    if (getenv("EGL_SHIM_LOG")) fprintf(stderr, "[egl_device_shim] libEGL %p query %p getplat %p\n", h, (void *)r_query, (void *)r_getplat);
}

static EGLDisplay device_display(void) {
    int idx = wanted();
    load_egl();
    if (idx < 0 || !r_query || !r_getplat) return 0;
    EGLDeviceEXT devs[64];
    EGLint n = 0;
    if (!r_query(64, devs, &n) || idx >= n) return 0;
    EGLDisplay d = r_getplat(EGL_PLATFORM_DEVICE_EXT, devs[idx], 0);
    if (getenv("EGL_SHIM_LOG")) fprintf(stderr, "[egl_device_shim] using EGL device %d of %d -> display %p\n", idx, n, d);
    return d;
}

static EGLDisplay my_getdisp(EGLNativeDisplayType native) {
    EGLDisplay d = device_display();
    return d ? d : (r_getdisp ? r_getdisp(native) : 0);
}

static EGLDisplay my_getplat(EGLenum platform, void *native, const EGLint *attribs) {
    EGLDisplay d = device_display();
    return d ? d : r_getplat(platform, native, attribs);
}

static EGLBoolean my_query(EGLint max, EGLDeviceEXT *devs, EGLint *num) {
    int idx = wanted();
    load_egl();
    EGLDeviceEXT all[64];
    EGLint n = 0;
    if (idx < 0 || !r_query(64, all, &n) || idx >= n) return r_query(max, devs, num);
    if (!devs) { *num = 1; return 1; }
    if (max < 1) { *num = 0; return 1; }
    devs[0] = all[idx];
    *num = 1;
    return 1;
}

void *dlsym(void *handle, const char *name) {
    init_real();
    if (name && strncmp(name, "egl", 3) == 0) {
        if (getenv("EGL_SHIM_LOG")) fprintf(stderr, "[egl_device_shim] dlsym %s\n", name);
        if (wanted() >= 0) {
            load_egl();
            if (!strcmp(name, "eglGetDisplay")) return my_getdisp;
            if (!strcmp(name, "eglGetPlatformDisplay")) return my_getplat;
            if (!strcmp(name, "eglQueryDevicesEXT")) return my_query;
        }
    }
    return real_dlsym(handle, name);
}
