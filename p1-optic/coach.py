"""P1 fittings anchored in world metres. Decorative details are reconstructed, not measured."""
import bpy,math,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
def install(ob,mats,bsdf,mount):
    bright=bsdf('satin reflector',(.78,.746,.685),.205,.78,.65)
    steel=bsdf('interior brushed metal',(.25,.24,.21),.29,.72,.31)
    black=mats['seal']
    for item in list(bpy.context.scene.objects):
        if 'grille_upper_chrome' in item.name:item.data.materials[0]=bright
    def ring(name,p,ry,rz,depth,mat,tilt=0):
        curve=bpy.data.curves.new(name,'CURVE');curve.dimensions='3D';curve.bevel_depth=depth;curve.bevel_resolution=3
        sp=curve.splines.new('POLY');sp.points.add(79);sp.use_cyclic_u=True
        for idx,q in enumerate(sp.points):
            a=idx*math.pi/40
            q.co=(p[0]-tilt*rz*math.sin(a),p[1]+ry*math.cos(a),p[2]+rz*math.sin(a),1)
        curve.materials.append(mat);mount(curve,name)
    def oval(name,p,r,mat):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,location=p)
        m=bpy.context.object;m.name=name;m.dimensions=r;m.data.materials.append(mat)
        for f in m.data.polygons:f.use_smooth=True
    def mesh(name,vs,fs,mat):
        me=bpy.data.meshes.new(name);me.from_pydata(vs,[],fs);me.update();me.materials.append(mat)
        return mount(me,name)
    # Folded brightwork follows the upper grille. Badge tilted with the bumper face.
    for sign in (-1,1):
        def strip(s):
            vs=[];fs=[]
            for i in range(65):
                t=i/64;y=.069+.381*t
                for j in range(5):
                    u=j/4;z=.683+.080*t**.69+u*.017*(1-.44*t)+s*.033
                    x=2.317-.368*y*y-.717*(z-.7)-5.652*(z-.7)**2+.014+.004*math.sin(math.pi*u)
                    vs.append((x,y*sign,z));k=len(vs)-1
                    if i*j:fs.append((k-6,k-1,k,k-5))
            mesh('curved grille strip',vs,fs,bright)
        strip(0)
    oval('enamel mount',(2.337,0,.679),(.05,.178,.112),black)
    for y,z,a,b,r in [(0,.679,.083,.052,.005),(0,.679,.020,.045,.003),(0,.695,.066,.021,.0035)]:
        ring('front insert',(2.369-(z-.679)*.59,y,z),a,b,r,bright,.59)
    for y,z,a,b,r in [(0,.966,.067,.042,.005),(0,.966,.015,.036,.003),(0,.979,.051,.016,.003)]:
        ring('trunk insert',(-2.326,y,z),a,b,r,bright,-.15)
    # Raycast on each lens so the reflector ridges are recessed beneath its own surface.
    bpy.context.view_layer.update()
    lamp=ob['headlight']
    lamp.data.materials[0]=bright
    tree=BVHTree.FromObject(lamp,bpy.context.evaluated_depsgraph_get())
    amber=bsdf('amber reflector',(.85,.175,.015),.215,.37,.67)
    for s in (-1,1):
        for start,stop,n,mat in [(.437,.493,14,bright),(.722,.797,18,amber)]:
            for j in range(n):
                y=start+(stop-start)*j/n
                verts=[];faces=[]
                for z in np.arange(.654,.784,.003):
                    tmp=[]
                    for k in range(3):
                        q,normal,ix,d=tree.ray_cast((2.56,s*(y+k*.0019),z),(-1,0,0),.62)
                        if ix is None or lamp.data.polygons[ix].material_index!=1:break
                        tmp.append((q.x-.009+.002*(k==1),q.y,q.z))
                    if len(tmp)==3:
                        h=len(verts);verts.extend(tmp)
                        if h and z-verts[h-1][2]<.004:
                            for b in (h,h+1):faces.append((b-3,b-2,b+1,b))
                if faces:mesh('faceted inset',verts,faces,mat)
    # Instrument surround and dial rings. Their exact profiles are estimates.
    for item in ('dashboard','seat','interior'):
        p=mats[item].node_tree.nodes['Principled BSDF']
        p.inputs['Sheen Weight'].default_value=.26 if item=='seat' else .055
    for key in ('glass','windshield'):
        m=mats[key];nt=m.node_tree
        glass=next(n for n in nt.nodes if n.type=='BSDF_GLASS')
        # A thin transparent shadow path lets the cabin receive direct daylight.
        path=nt.nodes.new('ShaderNodeLightPath');mix=nt.nodes.new('ShaderNodeMixShader')
        light=nt.nodes.new('ShaderNodeBsdfTransparent')
        light.inputs[0].default_value=(.77,.84,.81,1)
        nt.links.new(path.outputs['Is Shadow Ray'],mix.inputs[0]);nt.links.new(glass.outputs[0],mix.inputs[1]);nt.links.new(light.outputs[0],mix.inputs[2])
        nt.links.new(mix.outputs[0],next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL').inputs[0])
