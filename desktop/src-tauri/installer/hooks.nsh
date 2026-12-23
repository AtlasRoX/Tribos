; Hooks into Tauri's NSIS installer (tauri.bundle.conf.json).
;
; The template only overwrites files on an upgrade, so modules that the new version no longer ships would stay behind
; and could still be imported. Both hooks therefore remove the previous runtime\ and backend\ as a whole.
; They touch nothing else: user data (%LOCALAPPDATA%) is never deleted here.

; Removes the folder `dir` if it holds the file `marker`, so a folder of the same name that is not ours is left alone.
; Renaming first is the test that no file in it is in use: a rename is all or nothing, a recursive delete is not.
!macro TribosRemoveTree dir marker
  RMDir /r "${dir}.tribos-old" ; from an upgrade that was interrupted
  ${If} ${FileExists} "${dir}\${marker}"
    StrCpy $R9 0
    ${Do}
      ClearErrors
      Rename "${dir}" "${dir}.tribos-old"
      ${IfNot} ${Errors}
        ${ExitDo}
      ${EndIf}
      IntOp $R9 $R9 + 1
      ${If} $R9 > 60 ; 15 s: the engine gets 4 s to finish its writes after the window closes
        ${IfNot} ${Silent}
          MessageBox MB_ICONSTOP|MB_OK "Files in ${dir} are still in use. Close Tribos and try again."
        ${EndIf}
        SetErrorLevel 1
        Abort "Files in ${dir} are still in use."
      ${EndIf}
      Sleep 250
    ${Loop}
    RMDir /r "${dir}.tribos-old"
  ${EndIf}
!macroend

; The template runs its own check only after these hooks, and the engine holds its files as long as the app runs.
; Closing the app also ends the engine and every solver process: they belong to the app's job object.
!macro TribosRemovePrevious
  !insertmacro CheckIfAppIsRunning "$INSTDIR\${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  !insertmacro TribosRemoveTree "$INSTDIR\runtime" "python312.dll"
  !insertmacro TribosRemoveTree "$INSTDIR\backend" "app\backend\desktop.py"
!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro TribosRemovePrevious
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro TribosRemovePrevious
!macroend
