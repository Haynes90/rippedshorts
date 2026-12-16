// No telemetry SDK, transport or identifiers in the embedded editor.
export const observeStudioDownload=<T>(action:()=>Promise<T>,..._args:unknown[])=>action()
export const studioDownloadRequested=(..._args:unknown[])=>undefined
export const trackAutoChoiceOverridden=(..._args:unknown[])=>undefined
