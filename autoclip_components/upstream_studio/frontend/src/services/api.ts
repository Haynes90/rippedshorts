declare global {interface Window {RippedEngineConfig:{base:string;scope:string;sourceAvailable?:boolean;captionContract?:{positions:Record<string,number>;sizes:Record<string,number>};exportId?:string;readonly:boolean;frozen:boolean}}}
export function engineBase(){
 const base=window.RippedEngineConfig?.base
 if(!base||!/^\/api\/ripped-shorts\/review\/[A-Za-z0-9_-]+\/clip\/[A-Za-z0-9:_-]+\/engine$/.test(base))throw Error('Invalid editor authorization boundary')
 if(!/^[A-Za-z0-9_-]{1,96}$/.test(window.RippedEngineConfig.scope)||typeof window.RippedEngineConfig.readonly!=='boolean'||typeof window.RippedEngineConfig.frozen!=='boolean')throw Error('Invalid editor identity or permissions'); if(window.RippedEngineConfig.exportId&&!/^[A-Za-z0-9_-]{1,96}$/.test(window.RippedEngineConfig.exportId))throw Error('Invalid export identity'); return base
}
export async function request<T>(path:string,method='GET',body?:unknown,signal?:AbortSignal):Promise<T>{
 if(!path.startsWith('/')||path.includes('..')||path.includes('\\'))throw Error('Invalid editor route')
 if(method!=='GET'&&(window.RippedEngineConfig.readonly||window.RippedEngineConfig.frozen))throw Error('This session cannot change the asset')
 const response=await fetch(engineBase()+path,{method,signal,credentials:'same-origin',cache:'no-store',headers:body===undefined?{}:{'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)})
 if(!response.ok){let detail='Editor request failed ('+response.status+')';try{const value=await response.json();detail=typeof value.detail==='string'?value.detail:detail}catch{};throw Object.assign(Error(detail),{response:{status:response.status,data:{detail}}})}
 return response.json()
}
export default {defaults:{get baseURL(){return engineBase()}},get:<T>(path:string,options?:{signal?:AbortSignal;params?:Record<string,unknown>})=>request<T>(path+(options?.params?'?'+new URLSearchParams(Object.entries(options.params).filter(([,v])=>v!==undefined).map(([k,v])=>[k,String(v)])):'') ,'GET',undefined,options?.signal),post:<T>(path:string,body?:unknown)=>request<T>(path,'POST',body),put:<T>(path:string,body?:unknown)=>request<T>(path,'PUT',body),delete:<T>(path:string)=>request<T>(path,'DELETE')}
