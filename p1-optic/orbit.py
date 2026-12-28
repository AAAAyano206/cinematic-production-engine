"""P1 only. One static asset and one stationary world, independent moving camera."""
import sys,math,hashlib,os
from pathlib import Path
src=Path(__file__).with_name('scene.py')
exec(compile(src.read_text().split("if mode in ['audit','verify']:studio()")[0],str(src),'exec'))
candidate,rev,width=args[4:7]
rev=int(rev);width=int(width)
if candidate=='camry':
    if rev>=9:
        original=classify
        def classify(idx,name):
            if "bumperextra" in name.lower():return "grille"
            return original(idx,name)
    mats=materials();ob,wheels=build(mats,True)
    mats['wheel_log']=wheels
    import optics,lampshell
    if rev>=8:
        import hub
        hub._SP_W*=np.linspace(1.69,1.05,len(hub._SP_W))
        hub._SP_PF+=np.sin(np.linspace(0,math.pi,len(hub._SP_PF)))*.006
        hub._SP_TWIST=math.radians(2)
        hub.SPOKES=12
    optics.setup_stage(scene,world,ob,mats,mode,dst)
    lampshell.install(ob,mats,contained=True)
    scene.use_nodes=False
    bpy.data.objects.remove(bpy.data.objects['asphalt'],do_unlink=True)
    paint=mats['paint'].node_tree.nodes['Principled BSDF']
    paint.inputs['Base Color'].default_value=(.055,.092,.134,1)
    paint.inputs['Roughness'].default_value=.23
    paint.inputs['Coat Roughness'].default_value=.089
    if rev in (1,3,5,6) or rev>=7:
        paint.inputs['Base Color'].default_value=(.39,.291,.179,1)
        paint.inputs['Metallic'].default_value=.67
        paint.inputs['Coat Roughness'].default_value=.055
    if rev>=7:
        import wells
        wells.build(mats,ob,rev)
    if rev>=9:
        import learned
        learned.apply(paint)
    if rev>=12:
        import finish
        if rev in (20,21,22):import flushfit as finish
        if rev==21:finish.install(mats,mount,bsdf,True,True)
        else:finish.install(mats,mount,bsdf,rev>=14)
    if rev>=14:
        import mould
        mould.install(ob,wheels,mount,bsdf)
    if rev>=16:
        import coach
        coach.install(ob,mats,bsdf,mount)
        if rev in (30,31):
            import split
            split.split(mats,"transmit" if rev==30 else "reflect")
else:
    bpy.ops.import_scene.gltf(filepath=str(Path('code/motor.glb').resolve()))
    for o in list(scene.objects):
        if o.type in ('CAMERA','LIGHT') and o!=cam:bpy.data.objects.remove(o,do_unlink=True)
    scene.camera=cam
    items=[o for o in scene.objects if o.type=='MESH']
    corners=np.asarray([o.matrix_world@Vector(pt) for o in items for pt in o.bound_box])
    lo,hi=corners.min(0),corners.max(0)
    print('museum extents',lo,hi,flush=True)
    offset=Vector((-(lo[0]+hi[0])/2,-(lo[1]+hi[1])/2,-lo[2]))
    for o in scene.objects:
        if o!=cam and o.parent is None:o.location+=offset
    wheels=[]
scene.render.film_transparent=False
scene.render.resolution_x=width;scene.render.resolution_y=width*9//16
scene.render.use_persistent_data=True
scene.render.image_settings.file_format='JPEG';scene.render.image_settings.quality=96
scene.render.image_settings.color_mode='RGB'
scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast'
scene.view_settings.exposure=-.3
scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.07
scene.cycles.sample_clamp_indirect=4
scene.cycles.denoiser='OPTIX' if rev!=6 else 'OPENIMAGEDENOISE'
scene.cycles.use_animated_seed=False
scene.cycles.max_bounces=7
world.cycles.sampling_method='MANUAL';world.cycles.sample_map_resolution=512 if rev==15 else 2048
env=nodes.new('ShaderNodeTexEnvironment');env.image=bpy.data.images.load(str(Path('code/garage.hdr' if rev in (17,19) else 'lite.hdr' if rev==15 else 'lot.hdr').resolve()))
links.new(env.outputs[0],sky.inputs[0]);sky.inputs[1].default_value=1.0
# Physical ground. Project the lower hemisphere in world metres once, never per camera.
bpy.ops.mesh.primitive_plane_add(size=160,location=(0,0,-.0001))
floor=bpy.context.object;floor.name='world-ground'
m=bsdf('road',(.13,.13,.13),.85);floor.data.materials.append(m)
nt=m.node_tree;add=nt.nodes.new;link=nt.links.new
coord=add('ShaderNodeNewGeometry')
vec=add('ShaderNodeVectorMath');vec.operation='SUBTRACT'
link(coord.outputs['Position'],vec.inputs[0]);vec.inputs[1].default_value=(0,0,1.66)
probe=add('ShaderNodeTexEnvironment');probe.image=env.image
link(vec.outputs[0],probe.inputs[0])
p=nt.nodes['Principled BSDF'];link(probe.outputs[0],p.inputs['Base Color'])
noise=add('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=88
link(coord.outputs['Position'],noise.inputs[0]);b=add('ShaderNodeBump');b.inputs['Distance'].default_value=.003
link(noise.outputs[0],b.inputs['Height']);link(b.outputs[0],p.inputs['Normal'])
if rev>=2:
    import enclosure
    enclosure.install(floor,env)
if rev>=10:
    import forecourt
    forecourt.install(floor)
if rev>=13:
    import verge
    verge.install(floor)
    if rev==21:
        import bank
        bank.install(floor,mount)
elif rev>=11:
    import rail
    rail.install(mount,bsdf)
bpy.context.view_layer.update()
inventory=[(o.name,len(o.data.vertices),len(o.data.polygons),[round(v,4) for v in o.dimensions]) for o in scene.objects if o.type=='MESH']
def camera(i):
    if i<480:
        a=math.radians(28+126*i/479 if rev<18 or rev>=30 else 28+360*i/480)
    else:a=math.radians([0,45,90,135,180,270,32,106,150,-32,0][i-480])
    if candidate!="camry":a-=math.pi/2
    d=8.9 if candidate=='camry' else 6.35
    h=1.32+.49*math.sin(a+.4)
    look((d*math.cos(a),d*math.sin(a),h),(0,0,.735 if candidate=='camry' else .78),52)
    if i==490:
        rig=json.load(open('code/pose.json'));cam.matrix_world=Matrix(rig['pose']);cam.data.lens=rig['lens_mm']
        scene.render.resolution_x=1224;scene.render.resolution_y=816
    if i==489:look((5.5,-3.5,1.54),(0,0,.78),39)
    if i==486:look((3.2,1.8,1.59),(.12,.07,1.019),58)
    if i==487:look((-.59,-.072,1.18),(.7,.18,.934),20)
    if i==488:look((2.23,2.5,.49),(1.458,.82,.32),52)
    bpy.context.view_layer.update()
if ids.startswith("ray"):
    import witness
    witness.evaluate(dst,scene,cam,camera,ids[3:])
    ids=""

for i in map(int,filter(None,ids.split(','))):
    scene.render.resolution_x=width;scene.render.resolution_y=width*9//16
    camera(i)
    before=time.time()
    scene.render.filepath=str((dst/f'{i:04}.jpg').resolve())
    bpy.ops.render.render(write_still=True)
    record=dict(i=i,eye=list(cam.location),lens=cam.data.lens,pose=[list(v) for v in cam.matrix_world],spp=spp,device=cards[0].name,time=time.time()-before,version=bpy.app.version_string)
    if i==int(ids.strip(',').split(',')[0]):record.update(inventory=inventory,wheels=wheels)
    (dst/f'{i:04}.json').write_text(json.dumps(record,default=float))
    print('DONE',i,record['time'],flush=True)
