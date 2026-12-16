export const isDesktopDownload=()=>false
export const saveLocalFile=async(..._args:unknown[]):Promise<never>=>{throw Error('Native downloads are unavailable in the website')}
export const saveStudioExport=saveLocalFile
