"""Original fitted lamp inserts and fictional test-vehicle ID, constructed before ray tracing."""
import bpy,math,numpy as np
from mathutils import Matrix
def install(mats,mount,bsdf,flush=False,hybrid=False):
    red=bsdf('garnet lens',(.30,.006,.003),.185,.22,.85)
    clear=bsdf('reflector',(.49,.49,.48),.245,.30,.89)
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
                    z=z0+(z1-z0)*h+u*u*.010
                    yy=y+.031*(1-h)*(1-u)+.016*h*u
                    x=-2.349+.221*yy**2+.152*(z-.87)+.44*(z-.881)**2+.32*(yy-.473)**2-.005+off
                    v.append((x,sign*yy,z))
                    k=len(v)-1
                    if i*j:f.append((k-8,k-1,k,k-7))
            o=part(name,v,f,material)
            if name=='gasket':
                mod=o.modifiers.new('socket','SOLIDIFY');mod.thickness=.024;mod.offset=0;mod.use_even_offset=False
        surface('gasket',.323,.586,.825,.946,.015,red)
        surface('inner lens',.326,.585,.828,.944,-.001,red)
        surface('reversing light',.35,.546,.861,.903,-.004,clear)
        for j in range(5):surface('ridge',.353,.544,.862+.009*j,.8645+.009*j,-.006,chrome)
    def block(x,y,z,dx,dy,dz,mat):
        bpy.ops.mesh.primitive_cube_add(size=1,location=(x,y,z))
        o=bpy.context.object;o.dimensions=(dx,dy,dz);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
        o.data.materials.append(mat)
        b=o.modifiers.new('rolled edge','BEVEL');b.width=min(.008,dx*.39);b.segments=3
    block(-2.322,0,.872,.016,.665,.019,chrome)
    if hybrid:
        block(-2.321,0,.868,.014,.671,.038,seal)
        block(-2.325,0,.877,.019,.673,.023,chrome)
    ink=bsdf('ink',(.008,.018,.03),.47)
    enamel=bsdf('plate enamel',(.65,.68,.62),.43,.06,.29)
    for s,x,h in [(-1,-2.324 if hybrid else -2.313,.755),(1,2.426 if flush else 2.455,.472)]:
        block(x-s*.039,0,h,.082,.333 if hybrid else .321,.171 if hybrid else .161,seal)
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
    for o in list(bpy.context.scene.objects):
        if o.name.startswith('trim51_bpillar'):
            for v in o.data.vertices:
                v.co.z+=max(0,1.073-v.co.z)*.131
                v.co.y*=.997
    for sign in (-1,1):
        def shell(name,profile,mat):
            n=len(profile);u=profile+[(x,y-.022,z) for x,y,z in profile]
            m=part(name,[(x,y*sign,z) for x,y,z in u],[tuple(range(n)),tuple(reversed(range(n,n*2)))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],mat)
            bevel=m.modifiers.new('turned edge','BEVEL');bevel.width=.003;bevel.segments=3
        shell('mirror base',[(.813,.852,.944),(1.044,.855,.946),(.862,.801,1.049),(.810,.807,1.058)],mats['black'])
        if hybrid:
            # Recess the base and expose the mounting arm. Two distinct sealing lips.
            shell('mirror rim',[(.817,.854,.949),(.998,.86,.951),(.984,.862,.962),(.813,.857,.962)],mats['seal'])
            shell('mirror mount',[(.853,.859,.956),(.965,.853,.956),(.887,.837,1.006),(.853,.843,1.012)],mats['grille'])
            block(.908,sign*.89,.981,.057,.094,.045,mats['black'])
        # Bent lower sill from behind the rear opening up to the front arch.
        verts=[];fs=[]
        section=[(.776,.198),(.829,.198),(.857,.214),(.868,.233),(.871,.251),(.864,.264),(.849,.284),(.838,.307),(.800,.30)]
        for i in range(67):
            t=i/66.;x=-.951+t*2.002
            for j,(y,z) in enumerate(section):
                end=max(0,1-min(i,66-i)/4)**2
                verts.append((x,sign*(y-.007*end),z+.004*end))
                k=len(verts)-1
                if i*j:fs.append((k-10,k-9,k,k-1))
        n=len(section);fs.extend([tuple(range(n)),tuple(range(len(verts)-n,len(verts)))])
        o=part('rocker',verts,fs,mats['paint'])
        for f in o.data.polygons:f.use_smooth=True
        for x in (-.900,1.005):
            shell('arch turn',[(x-.046,.847,.221),(x+.045,.847,.221),(x+.031,.858,.310),(x-.031,.858,.310)],mats['paint'])
