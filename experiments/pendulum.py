"""Blender 5.0 scene for the original Chronos calibration film.

Blender --background --factory-startup --offline-mode --disable-autoexec \
    -t 3 --python experiments/pendulum.py -- /tmp/chronos-dial --first 0 --last 30
The return stroke is symmetric. Camera capture is simulated in make_film.py.
"""
import argparse
import sys
import math
from math import sin, cos, pi, radians
from pathlib import Path
import bpy
from mathutils import Vector

p=argparse.ArgumentParser()
p.add_argument('folder',type=Path)
p.add_argument('--first',type=int,default=0)
p.add_argument('--last',type=int,default=0)
p.add_argument('--width',type=int,default=1280)
p.add_argument('--samples',type=int,default=20)
args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
args.folder.mkdir(exist_ok=True,parents=True)
base=Path(__file__).resolve().parents[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.engine='CYCLES'
sc.cycles.samples=args.samples
sc.cycles.use_denoising=True
sc.cycles.max_bounces=6
sc.cycles.diffuse_bounces=3
sc.cycles.glossy_bounces=4
sc.cycles.seed=641
sc.render.resolution_x=args.width
sc.render.resolution_y=round(args.width*9/16)
sc.render.resolution_percentage=100
sc.render.image_settings.file_format='PNG'
sc.render.image_settings.color_mode='RGB'
sc.render.image_settings.color_depth='8'
sc.render.image_settings.compression=8
sc.render.use_persistent_data=True
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.view_settings.exposure=-.25
world=bpy.data.worlds.new('Studio')
sc.world=world
world.use_nodes=True
world.node_tree.nodes['Background'].inputs[0].default_value=(.24,.29,.28,1.)
world.node_tree.nodes['Background'].inputs[1].default_value=.28

def rgb(spec):
    def linear(c):
        return c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4
    return tuple(linear(int(spec[i:i+2],16)/255) for i in [0,2,4])+(1.,)


def material(name,color,metal=0.,rough=.3,grain=0.,glow=0.):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    nodes=m.node_tree.nodes
    shader=nodes['Principled BSDF']
    shader.inputs['Base Color'].default_value=rgb(color)
    shader.inputs['Metallic'].default_value=metal
    shader.inputs['Roughness'].default_value=rough
    if glow:
        shader.inputs['Emission Color'].default_value=rgb(color)
        shader.inputs['Emission Strength'].default_value=glow
    if grain:
        coord=nodes.new('ShaderNodeTexCoord')
        noise=nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=155
        noise.inputs['Detail'].default_value=2.
        bump=nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=grain
        bump.inputs['Distance'].default_value=.012
        link=m.node_tree.links.new
        link(coord.outputs['Object'],noise.inputs['Vector'])
        link(noise.outputs['Fac'],bump.inputs['Height'])
        link(bump.outputs['Normal'],shader.inputs['Normal'])
    return m

gold=material('Satin brass','e3a65c',.94,.235,.09)
glint=material('Polished edge','ffd48d',1.,.112)
bronze=material('Edge patina','935828',.88,.275,.09)
green=material('Malachite enamel','183d36',.27,.37,.11)
rim=material('Deep green shell','0e211e',.40,.26,.06)
shadow=material('Shadow line','061913',.12,.35)
ivory=material('Luminous ivory paint','ffebba',.10,.37,0,.32)
muted=material('Olive ink','c3b380',.32,.42)
black=material('Obsidian','051916',.28,.25)
amber=material('Vermilion enamel','fe5d24',.17,.23,0,.22)
silver=material('Steel','bbc3bc',.91,.24)
font=bpy.data.fonts.load(str(base/'web/fonts/plex.ttf'))
namefont=bpy.data.fonts.load(str(base/'web/fonts/manrope.ttf'))


def finish(o,m,bevel=0.,smooth=False):
    o.data.materials.append(m)
    if bevel:
        b=o.modifiers.new('Machined chamfer','BEVEL')
        b.width=bevel
        b.segments=4
        b.limit_method='ANGLE'
        b.harden_normals=True
        o.modifiers.new('Face normals','WEIGHTED_NORMAL')
    if smooth:
        for f in o.data.polygons:
            f.use_smooth=True
    return o


def box(where,dims,m,bevel=0.,angle=0.):
    bpy.ops.mesh.primitive_cube_add(size=1, location=where)
    o=bpy.context.object
    o.dimensions=dims
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    o.rotation_euler.y=angle
    return finish(o,m,bevel)


def disc(x,y,z,r,depth,m,bevel=.0):
    bpy.ops.mesh.primitive_cylinder_add(vertices=128 if r>.2 else 40, radius=r, depth=depth,
        location=(x,y,z),rotation=(pi/2,0,0))
    return finish(bpy.context.object,m,bevel)


def ring(x,y,z,r,width,m):
    bpy.ops.mesh.primitive_torus_add(major_radius=r,minor_radius=width,
        major_segments=144 if r>.2 else 32,minor_segments=12,
        location=(x,y,z),rotation=(pi/2,0,0))
    return finish(bpy.context.object,m,smooth=True)


def line(points,width,m):
    c=bpy.data.curves.new('Engraving','CURVE')
    c.dimensions='3D'
    c.bevel_depth=width
    c.bevel_resolution=3
    c.resolution_u=1
    s=c.splines.new('POLY')
    s.points.add(len(points)-1)
    for pt,xyz in zip(s.points,points):
        pt.co=(*xyz,1.)
    o=bpy.data.objects.new('Inlay',c)
    sc.collection.objects.link(o)
    c.materials.append(m)
    return o


def label(text,x,y,z,size,m,face=font,space=1.,angle=0.):
    bpy.ops.object.text_add(location=(x,y,z),rotation=(pi/2,-angle,0.))
    o=bpy.context.object
    d=o.data
    d.font=face
    d.body=text
    d.size=size
    d.align_x='CENTER'
    d.align_y='CENTER'
    d.space_character=space
    d.resolution_u=10
    d.extrude=.0028
    d.bevel_depth=.0018
    d.bevel_resolution=2
    d.materials.append(m)
    return o


def lamp(where,at,watts,width,height,color):
    bpy.ops.object.light_add(type='AREA',location=where)
    o=bpy.context.object
    o.data.energy=watts
    o.data.color=rgb(color)[:3]
    o.data.shape='RECTANGLE'
    o.data.size=width
    o.data.size_y=height
    o.rotation_euler=(Vector(at)-o.location).to_track_quat('-Z','Y').to_euler()


# The gauge face is recessed inside a cast frame.
box((0,1.08,.7),(12,.6,8),rim,.19)
box((0,.72,.72),(9.8,.22,6.6),bronze,.09)
box((0,.56,.72),(9.66,.20,6.5),green,.09)
for sign in (-1,1):
    for radius,y,width,depth,mat in [(4.95,.35,.76,.72,rim),(4.62,.28,.13,.34,gold),
        (4.52,.38,.03,.20,shadow),(4.39,.45,.022,.038,muted),(5.16,.00,.075,.22,glint)]:
        box((sign*radius,y,.72),(width,depth,7.8),mat,min(.04,width/3))
    for height in (-.82,2.38):
        x=sign*4.12
        disc(x,.448,height,.125,.045,shadow,.01)
        disc(x,.426,height,.095,.028,gold,.013)
        box((x,.407,height),(.127,.01,.018),shadow,.003,.55*sign)
# An angular scale concentric with the pivot.
pivot=8.78
def mark(r,a,y=.452):
    return (r*sin(a),y,pivot-r*cos(a))
for r,w,m in [(9.22,.009,muted),(9.60,.013,ivory),(10.17,.006,muted)]:
    line([mark(r,radians(i/8)) for i in range(-207,208)],w,m)
for i in range(-50,51):
    a=radians(i*.5)
    big=i%10==0
    size=.343 if big else .219 if i%2==0 else .128
    width=.025 if big else .015 if i%2==0 else .009
    m=amber if not i else ivory
    box(mark(9.60-size/2,a,.446),(width,.014,size),m,.003,-a)
    if big:
        label(str(abs(i//2)),*mark(9.868,a,.444),.275,m,space=1.02,angle=a)
for sign in (-1,1):
    x=sign*3.23
    line([(x-.56,.444,1.52),(x+.56,.444,1.52)],.007,muted)
    line([(x-.56,.444,1.30),(x+.56,.444,1.30)],.007,muted)
label('CHRONOS',-3.23,.442,1.88,.286,ivory,namefont,1.25)
label('TYPE   01',-3.23,.442,1.413,.113,muted,space=1.2)
label('50 Hz',3.23,.442,1.88,.304,ivory,font,1.05)
label('AC   TEST',3.23,.442,1.413,.113,muted,space=1.2)
# The swinging assembly. One scene unit is about 12.25 cm for a
# seconds pendulum with a light arm and this swing amplitude.
fixed=set(bpy.data.objects)
box((0,-.045,5.08),(.127,.144,7.54),gold,.03)
box((0,-.124,5.06),(.054,.015,7.50),glint,.004)
box((0,-.047,1.66),(.34,.32,.256),bronze,.036)
box((0,-.079,1.75),(.33,.31,.069),gold,.016)
box((0,-.072,-.145),(.075,.112,.72),gold,.021)
box((0,-.075,-.527),(.058,.136,.39),amber,.009)
for y,r,depth,mat,bevel in [(.094,.895,.25,bronze,.04),(-.052,.937,.166,gold,.041),
        (-.172,.875,.246,glint,.085),(-.254,.803,.165,gold,.06),(-.329,.603,.045,bronze,.021),
        (-.337,.551,.061,rim,.03),(-.368,.435,.048,black,.023)]:
    disc(0,y,.72,r,depth,mat,bevel)
for y,r,w,mat in [(-.233,.875,.021,bronze),(-.326,.755,.014,glint),(-.341,.603,.015,glint),
                  (-.37,.525,.012,gold),(-.39,.428,.016,glint)]:
    ring(0,y,.72,r,w,mat)
for i in range(72):
    a=2*pi*i/72
    box((.678*sin(a),-.338,.72+.678*cos(a)),(.009,.005,.073 if i%6==0 else .036),
        bronze,.001,a)
for j,length in enumerate((.084,.238,.428,.226,.312,.105)):
    x=(j-2.5)*.084
    line([(x,-.398,.72-length/2),(x,-.398,.72+length/2)],.021,amber)
    for d in (-1,1):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.021,segments=12,ring_count=8,
            location=(x,-.398,.72+d*length/2))
        finish(bpy.context.object,amber,smooth=True)
moving=[o for o in bpy.data.objects if o not in fixed]
bob=bpy.data.objects.new('Arm',None)
sc.collection.objects.link(bob)
bob.location.z=pivot
for o in moving:
    o.parent=bob
    o.location.z-=pivot

lamp((-4,-5,6),(0,0,.6),720,3.8,4.1,'ffdfa8')
lamp((5,-3,3),(1,0,.7),420,1.6,4.7,'baf9ed')
lamp((1,-3,-5),(0,0,.7),98,3.2,1.0,'ffbc73')
lamp((-1.15,-7,4.45),(0,-.3,1),280,1.1,3.4,'fff1d2')
lamp((-3.75,-1.3,3),(0,0,1),135,1.,2.7,'ffb079')
bpy.ops.object.camera_add(location=(.47,-17.5,1.61))
camera=bpy.context.object
camera.rotation_euler=(Vector((0,.14,.95))-camera.location).to_track_quat('-Z','Y').to_euler()
camera.data.lens=64.
camera.data.dof.use_dof=True
camera.data.dof.focus_distance=17.55
camera.data.dof.aperture_fstop=1.5
sc.camera=camera
# First nonlinear correction to the small-angle pendulum solution. Period
# is two seconds. With terrestrial gravity the effective length is 0.988 m.
swing=radians(12.5)
for sample in range(args.first,args.last+1):
    w=2*pi*sample/60
    bob.rotation_euler.y=swing*cos(w)+swing**3/192*(cos(w)-cos(3*w))
    sc.render.filepath=str(args.folder/f'p{sample:02d}.png')
    bpy.ops.render.render(write_still=True)
