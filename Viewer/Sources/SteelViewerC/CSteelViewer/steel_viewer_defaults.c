// Default initializers for the C ABI structs; everything else is Swift (@_cdecl).
#include "steel_viewer.h"

#include <string.h>

void steel_viewer_shape_init(steel_viewer_shape* shape) {
    if (!shape)
        return;
    memset(shape, 0, sizeof *shape);
    shape->struct_size = (uint32_t)sizeof *shape;
    shape->kind = STEEL_VIEWER_BOX;
    shape->size[0] = shape->size[1] = shape->size[2] = 0.1f;
    shape->rotation[3] = 1.0f;
    shape->color[0] = shape->color[1] = shape->color[2] = 0.6f;
}

void steel_viewer_desc_init(steel_viewer_desc* desc) {
    if (!desc)
        return;
    memset(desc, 0, sizeof *desc);
    desc->struct_size = (uint32_t)sizeof *desc;
    desc->worlds = 1;
    desc->shows_ground = 1;
}
