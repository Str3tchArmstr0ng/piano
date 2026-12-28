/* Follows shoulders or fingers in camera frames, on this device. Nothing is stored or sent.
   MediaPipe by Google, Apache-2.0. */
import{FilesetResolver,HandLandmarker,PoseLandmarker}from'./vision_bundle.mjs';
const B=new URL('./',import.meta.url).href;let L=null,kind='';
async function make(k){const f=await FilesetResolver.forVisionTasks(B.replace(/\/$/,''),true);const C=k==='hand'?HandLandmarker:PoseLandmarker,o=d=>({baseOptions:{modelAssetPath:B+(k==='hand'?'hand_landmarker.task':'pose_landmarker_lite.task'),delegate:d},runningMode:'VIDEO',...(k==='hand'?{numHands:2}:{numPoses:1})});try{return await C.createFromOptions(f,o('CPU'))}catch(e){return await C.createFromOptions(f,o('GPU'))}}
onmessage=async e=>{const m=e.data;try{if(m.k==='open'){if(kind!==m.kind){L?.close();L=null;L=await make(m.kind);kind=m.kind}postMessage({k:'ready',kind})}
 else if(m.k==='f'&&L){const t0=performance.now(),r=L.detectForVideo(m.b,m.t);m.b.close();postMessage({k:'r',t:m.t,ms:performance.now()-t0,lm:r.landmarks,wl:r.worldLandmarks,hd:(r.handedness||[]).map(x=>x[0].categoryName)})}else m.b?.close()}catch(x){m.b?.close?.();postMessage({k:'err',e:String(x.message||x)})}};
