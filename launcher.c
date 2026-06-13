/*
 * Counterfeit Guard — Native Launcher v4 (instant file://)
 * ==========================================================
 * Spawns CounterfeitGuard.exe, immediately opens splash.html
 * via file:// protocol. Splash uses <meta> refresh to redirect
 * when server is ready.
 *
 * Compile: gcc -mwindows -O2 -static launcher.c -o Launcher.exe
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <stdio.h>

int WINAPI WinMain(
    HINSTANCE hInstance, HINSTANCE hPrevInstance,
    LPSTR lpCmdLine, int nCmdShow
) {
    (void)hInstance; (void)hPrevInstance; (void)lpCmdLine; (void)nCmdShow;

    wchar_t launcherDir[MAX_PATH];
    DWORD len = GetModuleFileNameW(NULL, launcherDir, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return 1;

    wchar_t *lastSlash = wcsrchr(launcherDir, L'\\');
    if (lastSlash) *lastSlash = L'\0';

    /* Spawn CounterfeitGuard.exe */
    wchar_t exePath[MAX_PATH];
    swprintf(exePath, MAX_PATH, L"%ls\\CounterfeitGuard.exe", launcherDir);

    STARTUPINFOW si = { sizeof(si) };
    PROCESS_INFORMATION pi = { 0 };
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_SHOW;

    CreateProcessW(exePath, NULL, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi);
    CloseHandle(pi.hThread);

    /* Open splash IMMEDIATELY via file:// */
    wchar_t splashPath[MAX_PATH];
    swprintf(splashPath, MAX_PATH, L"%ls\\_internal\\frontend\\dist\\splash.html", launcherDir);

    if (GetFileAttributesW(splashPath) != INVALID_FILE_ATTRIBUTES) {
        ShellExecuteW(NULL, L"open", splashPath, NULL, NULL, SW_SHOWNORMAL);
    }

    CloseHandle(pi.hProcess);
    return 0;
}
