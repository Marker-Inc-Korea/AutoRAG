using System;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

static class NodeLauncher
{
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct StartupInfo
    {
        public int cb;
        public string reserved, desktop, title;
        public int x, y, xSize, ySize, xCountChars, yCountChars, fillAttribute, flags;
        public short showWindow, reserved2Size;
        public IntPtr reserved2, stdInput, stdOutput, stdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct ProcessInformation
    {
        public IntPtr process, thread;
        public int processId, threadId;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CreateProcessW(string application, StringBuilder commandLine, IntPtr processAttributes,
        IntPtr threadAttributes, bool inheritHandles, uint flags, IntPtr environment, string directory,
        ref StartupInfo startup, out ProcessInformation information);
    [DllImport("kernel32.dll")] static extern IntPtr GetStdHandle(int which);
    [DllImport("kernel32.dll")] static extern bool SetHandleInformation(IntPtr handle, uint mask, uint flags);
    [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr handle, uint milliseconds);
    [DllImport("kernel32.dll")] static extern bool GetExitCodeProcess(IntPtr process, out uint code);
    [DllImport("kernel32.dll")] static extern uint ResumeThread(IntPtr thread);
    [DllImport("kernel32.dll")] static extern IntPtr CreateJobObject(IntPtr attributes, string name);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int kind, byte[] data, int size);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr GetCommandLineW();

    static string Arguments()
    {
        string line = Marshal.PtrToStringUni(GetCommandLineW());
        int end;
        if (line.StartsWith("\"")) end = line.IndexOf('"', 1) + 1;
        else { end = line.IndexOf(' '); if (end < 0) end = line.Length; }
        return line.Substring(end);
    }

    static int Main()
    {
        string self = System.Reflection.Assembly.GetExecutingAssembly().Location;
        string[] target = File.ReadAllLines(self + ".target", Encoding.UTF8);
        IntPtr job = CreateJobObject(IntPtr.Zero, null);
        byte[] limits = new byte[IntPtr.Size == 8 ? 144 : 112];
        BitConverter.GetBytes(0x2000).CopyTo(limits, 16);
        SetInformationJobObject(job, 9, limits, limits.Length);

        StartupInfo startup = new StartupInfo();
        startup.cb = Marshal.SizeOf(typeof(StartupInfo));
        startup.flags = 0x100;
        startup.stdInput = GetStdHandle(-10);
        startup.stdOutput = GetStdHandle(-11);
        startup.stdError = GetStdHandle(-12);
        foreach (IntPtr handle in new[] { startup.stdInput, startup.stdOutput, startup.stdError })
            SetHandleInformation(handle, 1, 1);

        ProcessInformation child;
        StringBuilder command = new StringBuilder("\"" + target[0] + "\" \"" + target[1] + "\"" + Arguments());
        if (!CreateProcessW(target[0], command, IntPtr.Zero, IntPtr.Zero, true, 4, IntPtr.Zero, null, ref startup, out child))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        AssignProcessToJobObject(job, child.process);
        ResumeThread(child.thread);
        WaitForSingleObject(child.process, 0xFFFFFFFF);
        uint code;
        GetExitCodeProcess(child.process, out code);
        return unchecked((int)code);
    }
}
