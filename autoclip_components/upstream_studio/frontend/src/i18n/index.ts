import i18next from 'i18next'
import {initReactI18next} from 'react-i18next'
import en from './locales/en.json'
void i18next.use(initReactI18next).init({lng:'en',fallbackLng:'en',resources:{en:{translation:en}},keySeparator:false,interpolation:{escapeValue:false},initAsync:false})
export const t=(key:string,options?:Record<string,unknown>)=>String(i18next.t(key,options as never))
export const getLocale=()=> 'en'
export default i18next
