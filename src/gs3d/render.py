from collections.abc import Iterator

import numpy as np
import trimesh

from .cameras import intrinsics, perspective
from .scene import material_tint, scene_meshes, texture_image, texture_rgb, vertex_colors

FAR_DEPTH = 1000.0
SURFACE_TOLERANCE = 0.003
# OpenCV camera axes (y down, z forward) to OpenGL (y up, z backward)
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])

_DEPTH_VERTEX_SHADER = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""

_DEPTH_FRAGMENT_SHADER = """
#version 330
out float depth;
void main() {
    depth = 1.0 / gl_FragCoord.w;
}
"""

_COLOR_VERTEX_SHADER = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec2 in_uv;
in vec3 in_col;
out vec2 v_uv;
out vec3 v_col;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_uv = in_uv;
    v_col = in_col;
}
"""

_COLOR_FRAGMENT_SHADER = """
#version 330
uniform sampler2D tex;
uniform int has_tex;
uniform vec3 tint;
in vec2 v_uv;
in vec3 v_col;
out vec4 color;
void main() {
    vec3 rgb = has_tex == 1 ? texture(tex, v_uv).rgb * tint : v_col;
    color = vec4(rgb, 1.0);
}
"""


def render_views(scene: trimesh.Scene, viewmats: np.ndarray, width: int) -> np.ndarray:
    """RGB images [V, width, width, 3] in [0, 1] on a white background."""
    import moderngl

    ctx = moderngl.create_standalone_context(backend="egl")
    prog = ctx.program(vertex_shader=_COLOR_VERTEX_SHADER, fragment_shader=_COLOR_FRAGMENT_SHADER)
    fbo = ctx.framebuffer(
        color_attachments=[ctx.texture((width, width), 4)],
        depth_attachment=ctx.depth_renderbuffer((width, width)),
    )
    fbo.use()
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.CULL_FACE)

    projection = perspective(width) @ CV_TO_GL

    draw_items = []
    textures: dict[int, moderngl.Texture] = {}
    for geom in scene_meshes(scene):
        image = texture_image(geom)
        uv = getattr(geom.visual, "uv", None)
        uv = np.asarray(uv, dtype=np.float32) if uv is not None else np.zeros((len(geom.vertices), 2), np.float32)
        verts = np.asarray(geom.vertices, dtype=np.float32)
        cols = vertex_colors(geom)
        faces = np.asarray(geom.faces, dtype=np.uint32)
        vbo_v = ctx.buffer(verts.tobytes())
        vbo_uv = ctx.buffer(uv.tobytes())
        vbo_c = ctx.buffer(cols.tobytes())
        ibo = ctx.buffer(faces.tobytes())
        vao = ctx.vertex_array(
            prog,
            [(vbo_v, "3f", "in_pos"), (vbo_uv, "2f", "in_uv"), (vbo_c, "3f", "in_col")],
            index_buffer=ibo,
        )
        tex_obj = None
        if image is not None:
            if id(image) not in textures:
                texture = texture_rgb(image)
                h, w = texture.shape[:2]
                created = ctx.texture((w, h), 3, np.flipud(texture).tobytes(), alignment=1)
                created.filter = (moderngl.LINEAR, moderngl.LINEAR)
                textures[id(image)] = created
            tex_obj = textures[id(image)]
        draw_items.append((vao, tex_obj, tuple(material_tint(geom).tolist())))

    images = np.zeros((len(viewmats), width, width, 3), dtype=np.float32)
    try:
        for i, viewmat in enumerate(viewmats):
            mvp = projection @ viewmat
            prog["mvp"].write(np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes())
            fbo.clear(1.0, 1.0, 1.0, 0.0)
            for vao, tex_obj, tint in draw_items:
                prog["tint"].value = tint
                if tex_obj is not None:
                    tex_obj.use(0)
                    prog["has_tex"].value = 1
                else:
                    prog["has_tex"].value = 0
                vao.render()
            raw = np.frombuffer(fbo.read(components=4, alignment=1), dtype=np.uint8)
            rgba = raw.reshape(width, width, 4)[::-1].astype(np.float32) / 255.0
            images[i] = rgba[..., :3]
    finally:
        for vao, _, _ in draw_items:
            vao.release()
        for tex_obj in textures.values():
            tex_obj.release()
        fbo.release()
        prog.release()
        ctx.release()
    return images


def render_depths(meshes: list[trimesh.Trimesh], viewmats: np.ndarray, width: int) -> Iterator[np.ndarray]:
    """Yield one [width, width] map of camera-space depth per view; FAR_DEPTH where nothing is hit."""
    import moderngl

    vertices = np.concatenate([np.asarray(m.vertices, dtype=np.float32) for m in meshes])
    offsets = np.cumsum([0, *(len(m.vertices) for m in meshes[:-1])])
    faces = np.concatenate([np.asarray(m.faces) + offset for m, offset in zip(meshes, offsets)]).astype(np.uint32)

    ctx = moderngl.create_standalone_context(backend="egl")
    try:
        prog = ctx.program(vertex_shader=_DEPTH_VERTEX_SHADER, fragment_shader=_DEPTH_FRAGMENT_SHADER)
        fbo = ctx.framebuffer(
            color_attachments=[ctx.texture((width, width), 1, dtype="f4")],
            depth_attachment=ctx.depth_renderbuffer((width, width)),
        )
        fbo.use()
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        vao = ctx.vertex_array(
            prog, [(ctx.buffer(vertices.tobytes()), "3f", "in_pos")], index_buffer=ctx.buffer(faces.tobytes())
        )
        projection = perspective(width) @ CV_TO_GL
        for viewmat in viewmats:
            prog["mvp"].write(np.ascontiguousarray((projection @ viewmat).T, dtype=np.float32).tobytes())
            fbo.clear(FAR_DEPTH, 0.0, 0.0, 0.0)
            vao.render()
            yield np.frombuffer(fbo.read(components=1, dtype="f4"), dtype=np.float32).reshape(width, width)[::-1].copy()
    finally:
        ctx.release()


def visible_surface(
    meshes: list[trimesh.Trimesh], points: np.ndarray, viewmats: np.ndarray, width: int
) -> np.ndarray:
    """True for surface points that at least one view sees."""
    focal = intrinsics(width)[0, 0]
    seen = np.zeros(len(points), dtype=bool)
    for viewmat, depth in zip(viewmats, render_depths(meshes, viewmats, width)):
        local = points @ viewmat[:3, :3].T + viewmat[:3, 3]
        pixels = np.floor(local[:, :2] / local[:, 2:] * focal + width / 2.0).astype(np.int64)
        inside = ((pixels >= 0) & (pixels < width)).all(axis=1)
        pixels = pixels.clip(0, width - 1)
        seen |= inside & (local[:, 2] <= depth[pixels[:, 1], pixels[:, 0]] + SURFACE_TOLERANCE)
    return seen
