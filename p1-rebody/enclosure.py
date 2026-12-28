"""Bounded ground and stationary photographic cyclorama in a common scene."""
import bpy
def install(floor,env):
    nt=floor.data.materials[0].node_tree
    add=nt.nodes.new;link=nt.links.new
    obj=nt.nodes.get('Geometry')
    envnode=next(x for x in nt.nodes if x.type=='TEX_ENVIRONMENT')
    pos=next(x for x in nt.nodes if x.type=='NEW_GEOMETRY')
    length=add('ShaderNodeVectorMath');length.operation='LENGTH';link(pos.outputs['Position'],length.inputs[0])
    ramp=add('ShaderNodeMapRange');ramp.inputs[1].default_value=3.25;ramp.inputs[2].default_value=6.8;link(length.outputs['Value'],ramp.inputs[0])
    em=add('ShaderNodeEmission');link(envnode.outputs[0],em.inputs[0])
    mix=add('ShaderNodeMixShader');link(ramp.outputs[0],mix.inputs[0])
    p=nt.nodes['Principled BSDF']
    link(p.outputs[0],mix.inputs[1]);link(em.outputs[0],mix.inputs[2])
    link(mix.outputs[0],nt.nodes['Material Output'].inputs[0])
    floor.data.materials[0].cycles.emission_sampling='NONE'
    bpy.ops.mesh.primitive_cylinder_add(vertices=256,radius=15,depth=68,end_fill_type='NOTHING',location=(0,0,32))
    wall=bpy.context.object
    wall.visible_shadow=False;wall.visible_diffuse=False;wall.visible_volume_scatter=False
    m=bpy.data.materials.new('street');m.use_nodes=True
    m.cycles.emission_sampling='NONE'
    wall.data.materials.append(m);nt=m.node_tree
    add=nt.nodes.new;link=nt.links.new
    geo=add('ShaderNodeNewGeometry')
    v=add('ShaderNodeVectorMath');v.operation='SUBTRACT';v.inputs[1].default_value=(0,0,1.66)
    link(geo.outputs['Position'],v.inputs[0])
    e=add('ShaderNodeTexEnvironment');e.image=env.image;link(v.outputs[0],e.inputs[0])
    em=add('ShaderNodeEmission');link(e.outputs[0],em.inputs[0]);link(em.outputs[0],nt.nodes['Material Output'].inputs[0])
