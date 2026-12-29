"""Original fitted lamp inserts and fictional test-vehicle ID, constructed before ray tracing."""
import bpy,math,numpy as np
from mathutils import Matrix
def install(mats,mount,bsdf,flush=False):
    red=bsdf('garnet lens',(.39,.008,.004),.205,.38,.91)
    clear=bsdf('reflector',(.47,.49,.45),.21,.68,.66)
    seal=mats['seal'];chrome=mats['chrome']
    def part(name,v,f,mat):
        me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update()
        me.materials.append(mat);return mount(me,name)
    for sign in [1,-1]:
        def surface(name,y0,y1,z0,z1,off,material):
            v=[];f=[]
            for i in range(22):
                u=i/21;y=y0+(y1-y0)*u
                for j in range(7):
                    h=j/6
                    z=z0+(z1-z0)*h+u*u*.022
                    yy=y+.029*(1-h)*(1-u)-h*u*(-.018)
                    x=-2.329+.173*yy**2+.158*(z-.87)+off
                    v.append((x,sign*yy,z))
                    k=len(v)-1
                    if i*j:f.append((k-8,k-1,k,k-7))
            o=part(name,v,f,material)
            if name=='gasket':
                mod=o.modifiers.new('socket','SOLIDIFY');mod.thickness=.099;mod.offset=0;mod.use_even_offset=False
        surface('gasket',.340,.565,.841,.956,.052,seal)
        surface('inner lens',.342,.562,.846,.952,-.001,red)
        surface('reversing light',.366,.549,.875,.924,-.004,clear)
        for j in range(5):surface('ridge',.37,.548,.877+.010*j,.879+.010*j,-.005,chrome)
    def block(x,y,z,dx,dy,dz,mat):
        bpy.ops.mesh.primitive_cube_add(size=1,location=(x,y,z))
        o=bpy.context.object;o.dimensions=(dx,dy,dz);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
        o.data.materials.append(mat)
        b=o.modifiers.new('rolled edge','BEVEL');b.width=min(.008,dx*.39);b.segments=3
    block(-2.329,0,.873,.025,.686,.036,chrome)
    ink=bsdf('ink',(.008,.018,.03),.47)
    enamel=bsdf('plate enamel',(.65,.68,.62),.43,.06,.29)
    for s,x,h in [(-1,-2.337,.756),(1,2.426 if flush else 2.455,.472)]:
        block(x-s*.039,0,h,.084,.336,.175,seal)
        block(x+s*.007,0,h,.009,.315,.155,enamel)
        d=bpy.data.curves.new('vehicle id','FONT');d.body='P1  028';d.size=.075;d.align_x='CENTER';d.align_y='CENTER'
        d.extrude=.0007;d.materials.append(ink)
        o=mount(d,'ID')
        o.rotation_euler=Matrix(((0,0,s),(s,0,0),(0,1,0))).to_euler();o.location=(x+s*.013,0,h)
        for y in [-.125,.125]:
            for z in [-.056,.056]:block(x+s*.013,y,h+z,.005,.008,.008,chrome)
    # Reduce the empty dark area in the original headlamp approximation.
    p=mats['headlight'].node_tree.nodes['Principled BSDF']
    p.inputs['Emission Color'].default_value=(.12,.135,.16,1)
    p.inputs['Emission Strength'].default_value=.22
