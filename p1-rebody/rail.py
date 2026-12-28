"""Foreground depth witness. Galvanised W-section with folded edge, posts and delineators."""
import math,bpy
def install(mount,bsdf):
    steel=bsdf('galvanised',(.315,.329,.34),.51,.72)
    dark=bsdf('aged edge',(.083,.088,.089),.59,.61)
    red=bsdf('amber',(.66,.094,.006),.28,.1,.7)
    n=steel.node_tree;noise=n.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=38.
    u=n.nodes.new('ShaderNodeTexCoord');n.links.new(u.outputs['Object'],noise.inputs[0])
    ramp=n.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color=(.082,.081,.078,1)
    ramp.color_ramp.elements[1].color=(.47,.48,.49,1)
    n.links.new(noise.outputs[0],ramp.inputs[0]);n.links.new(ramp.outputs[0],n.nodes['Principled BSDF'].inputs['Base Color'])
    def xy(a,r):return (r*math.cos(a),-r*math.sin(a))
    def block(a,r,z,w,d,h,mat):
        bpy.ops.mesh.primitive_cube_add(size=1,location=(*xy(a,r),z),rotation=(0,0,-a))
        o=bpy.context.object;o.scale=(d,w,h);o.data.materials.append(mat)
    R=18.8
    profile=[(.10,.405),(.101,.426),(.048,.436),(0,.506),(0,.53),(.065,.584),(.065,.601),(0,.657),(0,.68),(.046,.744),(.105,.746),(.11,.729)]
    for i in range(-5,21):
        a=i*.20
        block(a,R+.166,.387,.145,.092,.774,dark)
        block(a,R+.1,.585,.173,.097,.292,steel)
        verts=[];faces=[]
        for j in range(8):
            ang=a+.20*j/7-.0006
            for k,(dep,h) in enumerate(profile):
                verts.append((*xy(ang,R+dep-.002*(i%2)),h+.007*math.sin(ang*6)))
                if j*k:
                    l=len(verts)-1;f=l-len(profile)
                    faces.append((f-1,l-1,l,f))
        me=bpy.data.meshes.new('formed steel');me.from_pydata(verts,[],faces);me.materials.append(steel)
        mount(me,'guard')
        if i%2==0:
            block(a,R+.16,.82,.095,.046,.184,steel)
            block(a,R+.135,.856,.075,.01,.072,red)
        for z in [.512,.667]:block(a,R-.005,z,.026,.016,.026,dark)
