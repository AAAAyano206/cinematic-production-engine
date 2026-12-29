"""Replace the distorted close portion of the panorama by a metric asphalt surface."""
import bpy
from pathlib import Path
def install(floor):
    nt=floor.data.materials[0].node_tree
    add=nt.nodes.new;link=nt.links.new;p=nt.nodes['Principled BSDF']
    pos=next(x for x in nt.nodes if x.type=='NEW_GEOMETRY')
    scale=add('ShaderNodeVectorMath');scale.operation='SCALE';scale.inputs['Scale'].default_value=.123
    link(pos.outputs['Position'],scale.inputs[0])
    def tex(kind):
        n=add('ShaderNodeTexImage');n.image=bpy.data.images.load(str(Path('code/aerial_asphalt_01_'+kind+'_2k.jpg').resolve()))
        if kind!='diff':n.image.colorspace_settings.name='Non-Color'
        link(scale.outputs[0],n.inputs[0]);return n.outputs[0]
    link(tex('diff'),p.inputs['Base Color']);link(tex('rough'),p.inputs['Roughness'])
    b=add('ShaderNodeBump');b.inputs['Strength'].default_value=.4;b.inputs['Distance'].default_value=.009
    link(tex('disp'),b.inputs['Height']);link(b.outputs[0],p.inputs['Normal'])
    link(p.outputs[0],nt.nodes['Material Output'].inputs[0])
    for o in bpy.context.scene.objects:
        if o.type=='MESH' and o.data.materials and o.data.materials[0].name=='street':
            o.scale.x=o.scale.y=2
            v=next(n for n in o.data.materials[0].node_tree.nodes if n.type=='VECT_MATH')
            v.inputs[1].default_value=(0,0,4.3)
        if o.name.endswith('-recess') and o.name.startswith('hubcap-'):o.hide_render=True
