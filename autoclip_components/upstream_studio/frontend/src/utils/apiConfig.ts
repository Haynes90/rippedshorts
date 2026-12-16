// Same-origin host worker; no desktop port discovery or new connection.
export const apiConfigManager={addListener:(_callback:(config:{isReady:boolean})=>void)=>()=>undefined}
