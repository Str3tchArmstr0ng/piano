/* Reads a photo of sheet music, entirely on this device.
   Uses homr (https://github.com/liebharc/homr), licensed under AGPL-3.0, unchanged, from py/homr-1.0.0-py3-none-any.whl.
   Model weights: homr contributors, CC BY-SA 4.0 (weights stored in half precision to make the download smaller). */
import * as ort from './py/ort.wasm.min.mjs';
import{loadPyodide}from'./py/pyodide.mjs';
const B=new URL('./',import.meta.url).href,say=(k,o)=>postMessage({k,...o});
ort.env.wasm.wasmPaths=B+'py/';ort.env.wasm.numThreads=self.crossOriginIsolated?Math.min(4,navigator.hardwareConcurrency||1):1;ort.env.logLevel='error';
const FILE=n=>/segnet/.test(n)?'segnet':/encoder/.test(n)?'encoder':/decoder/.test(n)?'decoder':/numbers/.test(n)?'numbers':/pieces/.test(n)?'pieces':/relations/.test(n)?'relations':n;
const S=[],TY={float32:Float32Array,int64:BigInt64Array,int32:Int32Array,bool:Uint8Array,uint8:Uint8Array};
globalThis.ortJs={
 /* only one group of models stays in memory at a time, so a tablet can cope */
 async open(path){const f=FILE(path);S.push(null);const h={i:S.length-1,f};await this.wake(h);h.inp=S[h.i].inputNames;h.out=S[h.i].outputNames;return h},
 async wake(h){if(S[h.i])return;const f=h.f,g=x=>x==='segnet'?1:/text/.test(x)?3:/coder|numbers/.test(x)?2:0;if(g(f))for(let i=0;i<S.length;i++)if(S[i]&&g(S[i].f)&&g(S[i].f)!==g(f)){await S[i].release();S[i]=null}say('load',{f});const r=await fetch(B+'models/'+f+'.onnx');if(!r.ok)throw Error('Could not load '+f);const s=await ort.InferenceSession.create(new Uint8Array(await r.arrayBuffer()),{executionProviders:['wasm'],graphOptimizationLevel:'all',enableCpuMemArena:false});s.f=f;S[h.i]=s},
 tensor(type,dims,u8){const b=u8.slice().buffer;return new ort.Tensor(type,new TY[type](b),dims)},
 async run(h,names,tensors,out){await this.wake(h);const f={};names.forEach((n,i)=>f[n]=tensors[i]);const r=await S[h.i].run(f,out);say('run',{f:h.f});return out.map(n=>r[n])},
 bytes:t=>new Uint8Array(t.data.buffer,t.data.byteOffset,t.data.byteLength),
 async close(h){await S[h.i]?.release();S[h.i]=null}};
const SHIM=`
import sys,types,os,numpy as np
from js import ortJs,Uint8Array
from pyodide.ffi import run_sync,to_js
T={'float32':np.float32,'int64':np.int64,'int32':np.int32,'bool':np.bool_,'uint8':np.uint8}
class OrtValue:
    def __init__(s,t):s.t=t
    @staticmethod
    def ortvalue_from_numpy(a,*k):return OrtValue(tensor(a))
    def numpy(s):
        return np.frombuffer(ortJs.bytes(s.t).to_bytes(),dtype=T[s.t.type]).reshape([int(x) for x in s.t.dims])
def tensor(a):
    a=np.ascontiguousarray(a);u=Uint8Array.new(a.nbytes)
    if a.nbytes:u.assign(a.reshape(-1).view(np.uint8))
    return ortJs.tensor(a.dtype.name,to_js([int(x) for x in a.shape]),u)
class Meta:
    def __init__(s,n):s.name=n
class IO:
    def __init__(s):s.i={};s.o=[];s.r=[]
    def bind_cpu_input(s,n,a):s.i[n]=tensor(a)
    def bind_ortvalue_input(s,n,v):s.i[n]=v.t
    def bind_output(s,n,*k):
        if n not in s.o:s.o.append(n)
    def get_outputs(s):return s.r
class InferenceSession:
    def __init__(s,path,*a,**k):s.h=run_sync(ortJs.open(str(path)))
    def get_providers(s):return ['CPUExecutionProvider']
    def get_inputs(s):return [Meta(x) for x in s.h.inp]
    def get_outputs(s):return [Meta(x) for x in s.h.out]
    def io_binding(s):return IO()
    def go(s,i,o):return [OrtValue(t) for t in run_sync(ortJs.run(s.h,to_js(list(i)),to_js(list(i.values())),to_js(o)))]
    def run_with_iobinding(s,iobinding):iobinding.r=s.go(iobinding.i,iobinding.o)
    def run(s,o,i,*k):return [v.numpy() for v in s.go({k:tensor(v) for k,v in i.items()},list(o or s.h.out))]
m=types.ModuleType('onnxruntime');m.InferenceSession=InferenceSession;m.OrtValue=OrtValue;m.get_available_providers=lambda:['CPUExecutionProvider'];m.SessionOptions=type('SessionOptions',(),{});m.set_default_logger_severity=lambda *a:None
sys.modules['onnxruntime']=m
# parts of the reader that this app does not use: PDF input, downloads, title reading
class Off(types.ModuleType):
    def __getattr__(s,n):
        if n.startswith('__'):raise AttributeError(n)
        return type(n,(),{})
for n in ['pypdfium2','requests','rapidocr','rapidocr.utils','rapidocr.utils.output']:sys.modules[n]=Off(n)
`;
const MAIN=`
import homr.main as H,json,gc,time
from homr.number_recognition import model_path as _np
import homr.staff_relations as _sr
for p in [_np,_sr.model_path,_sr.horizontal_model_path]:
    os.makedirs(os.path.dirname(p),exist_ok=True);open(p,'a').close()
_last=[]
_gen=H.generate_xml
def _keep(args,staffs,*a,**k):
    _last[:]=staffs;return _gen(args,staffs,*a,**k)
H.generate_xml=_keep
def read(path):
    c=H.ProcessingConfig(enable_debug=False,enable_cache=False,write_staff_positions=False,read_staff_positions=False,selected_staff=-1,transformer_use_gpu=False,segnet_use_gpu=False,coreml_encoder=False,title_detection=False)
    x=H.process_image(path,c,H.XmlGeneratorArguments())
    pos=[[[s.rhythm,s.position,list(map(float,s.image_coordinates)) if s.image_coordinates else None] for s in v] for v in _last]
    r=json.dumps({'xml':open(x).read(),'pos':pos});gc.collect();return r
`;
let py=null,ch=false;
async function boot(){if(py)return py;if(!WebAssembly.Suspending)throw Error('OLD_BROWSER');say('load',{f:'python'});py=await loadPyodide({indexURL:B+'py/',stdout:()=>{},stderr:s=>say('log',{s})});await py.loadPackage(['numpy','opencv-python','pillow','typing-extensions'],{messageCallback:()=>{}});const w=await(await fetch(B+'py/homr-1.0.0-py3-none-any.whl')).arrayBuffer();py.unpackArchive(w,'wheel');await py.runPythonAsync(SHIM);await py.runPythonAsync(MAIN);return py}
onmessage=async e=>{const{id,img}=e.data;try{const p=await boot();p.FS.writeFile('/tmp/page.jpg',new Uint8Array(img));say('start',{id});const r=JSON.parse(await p.runPythonAsync("read('/tmp/page.jpg')"));let words=[];try{if(!ch){p.globals.set('CHJ',await(await fetch(B+'chars.json')).text());await p.runPythonAsync("CH=json.loads(CHJ);DET='textfind';REC='textread'\n"+await(await fetch(B+'chords.py')).text());ch=true}say('words',{id});words=JSON.parse(await p.runPythonAsync("json.dumps(words('/tmp/page.jpg'))"))}catch(x){say('log',{s:'chords: '+x})}say('done',{id,...r,words})}catch(x){say('fail',{id,e:String(x.message||x).slice(-1500),old:/OLD_BROWSER/.test(x),none:/NoStaffDetected|no staff/i.test(x)})}};
