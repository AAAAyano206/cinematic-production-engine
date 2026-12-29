"""Lift the photographic verge onto a curved world-space embankment.
This is a coarse projected proxy, not a recovered street scan.
"""
import bpy,math
def install(floor,mount):
    m=floor.data.materials[0];nt=m.node_tree;link=nt.links.new
    # Flatten radius only on the distant ring. Near contact uses the same asphalt BSDF.
    p=next(n for n in nt.nodes if n.type=='NEW_GEOMETRY')
    step=next(n for n in nt.nodes if n.type=='MAP_RANGE')
    step.inputs[1].default_value=14.;step.inputs[2].default_value=20.
    r=next(n for n in nt.nodes if n.type=='VECT_MATH' and n.operation=='LENGTH')
    wave=nt.nodes.new('ShaderNodeTexNoise')
    wave.inputs['Scale'].default_value=.35;wave.inputs['Detail'].default_value=4.
    link(p.outputs['Position'],wave.inputs[0])
    value=nt.nodes.new('ShaderNodeMath');value.operation='MULTIPLY_ADD'
    link(wave.outputs[0],value.inputs[0]);value.inputs[1].default_value=7.;value.inputs[2].default_value=-3.5
    add=nt.nodes.new('ShaderNodeMath');add.operation='ADD'
    link(r.outputs['Value'],add.inputs[0]);link(value.outputs[0],add.inputs[1])
    link(add.outputs[0],step.inputs[0])
    # Tangent profile interpolates from an apron into the near-vertical part of the panorama.
    verts=[];faces=[]
    n=512
    for i in range(n):
        a=i*2*math.pi/n
        radius=24.+.63*math.sin(5*a)+.41*math.cos(7*a)+.19*math.sin(15*a)
        for j in range(21):
            t=j/20
            rad=radius-10*(1-t)**2
            h=18*t*t*t
            verts.append((math.cos(a)*rad,math.sin(a)*rad,h))
            if j:
                k=i*21+j;l=((i+1)%n)*21+j
                faces.append((k-1,k,l,l-1))
    me=bpy.data.meshes.new('verge geometry');me.from_pydata(verts,[],faces);me.update();me.materials.append(m)
    for f in me.polygons:f.use_smooth=True
    bank=mount(me,'distant rise');bank.visible_shadow=False;bank.visible_diffuse=False
