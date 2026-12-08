// StudyRhythm: the smartphone's screen in a window of this PC - the executable to double-click
// (smartphone_screen.exe, built by build_screen.cmd with the C# compiler that comes with Windows).
//
// It does one thing: it runs phone_screen.cmd - the one beside it, else the one in a folder directly below it (the
// executable's place is the top folder, one above this folder) - in this console window, with that script's folder as
// the working folder, and passes on its arguments and its exit code. Everything about the phone (adb, which phone,
// scrcpy, the messages when the phone is not there) is in phone_screen.cmd, so the two never differ.
// (C# 5 only: that is what the compiler of .NET Framework 4 reads.)
using System;
using System.Diagnostics;
using System.IO;
using System.Text;

static class SmartphoneScreen
{
    const string Script = "phone_screen.cmd";

    static string Find(string here)
    {
        string beside = Path.Combine(here, Script);
        if (File.Exists(beside)) return beside;
        string[] folders = Directory.GetDirectories(here);
        Array.Sort(folders, StringComparer.OrdinalIgnoreCase);
        foreach (string folder in folders)
        {
            string below = Path.Combine(folder, Script);
            if (File.Exists(below)) return below;
        }
        return null;
    }

    static string Quoted(string arg)
    {
        return arg.Length == 0 || arg.IndexOfAny(new[] { ' ', '\t', '&', '^', '(', ')' }) >= 0 ? "\"" + arg + "\"" : arg;
    }

    static void Wait()
    {
        Console.WriteLine("아무 키나 누르면 닫힙니다.");
        try { Console.ReadKey(true); } catch (InvalidOperationException) { }   // (no keyboard: started by a program)
    }

    static int Main(string[] args)
    {
        try { Console.Title = "StudyRhythm 스마트폰 화면"; } catch (IOException) { }
        string here = AppDomain.CurrentDomain.BaseDirectory;
        string script = Find(here);
        if (script == null)
        {
            Console.WriteLine(Script + " 를 찾지 못했습니다: " + here);
            Console.WriteLine("이 실행파일은 스마트폰 앱 폴더의 한 칸 위(저장소 최상위)에 두고 실행합니다.");
            Wait();
            return 1;
        }
        var line = new StringBuilder("/c \"\"" + script + "\"");
        foreach (string arg in args) line.Append(' ').Append(Quoted(arg));
        line.Append('"');
        var start = new ProcessStartInfo(Environment.GetEnvironmentVariable("ComSpec") ?? "cmd.exe", line.ToString());
        start.UseShellExecute = false;                      // in this console window, like the script itself
        start.WorkingDirectory = Path.GetDirectoryName(script);
        using (Process run = Process.Start(start))
        {
            run.WaitForExit();
            return run.ExitCode;
        }
    }
}
